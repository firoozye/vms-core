module Q = Queue_estimator

let assert_close name expected actual =
  if Float.abs (expected -. actual) > 1e-12 then
    failwith (Printf.sprintf "%s: expected %.15g, got %.15g" name expected actual)

let test_visible_fifo () =
  let e = Q.create Q.Pessimistic ~tick:100 in
  Q.join e ~level_volume:500 ~own_size:100 ~time_ns:1_000_000_000;
  assert_close "join" 500.0 (Q.ahead e);
  (* Hidden print ignored in Visible_fifo *)
  Q.on_print e ~d:100 ~level_volume:600 ~visible:false ~conflated:false
    ~dist_ticks:0.0 ~best_vol_own_side:600 ~best_vol_other_side:400
    ~spread_ticks:1.0 ~time_ns:1_001_000_000;
  assert_close "hidden ignored" 500.0 (Q.ahead e);
  (* Visible trade subtracts d and clamps *)
  Q.on_print e ~d:200 ~level_volume:600 ~visible:true ~conflated:false
    ~dist_ticks:0.0 ~best_vol_own_side:600 ~best_vol_other_side:400
    ~spread_ticks:1.0 ~time_ns:1_002_000_000;
  assert_close "visible trade" 300.0 (Q.ahead e)

let test_depth_match_and_size_match () =
  let cm = Q.Size_match { p_matched = 0.05; p_unmatched = 0.90 } in
  let e = Q.create_with_prints cm Q.Depth_match ~tick:100 in
  Q.join e ~level_volume:400 ~own_size:100 ~time_ns:0;
  Q.on_add e ~d:150;
  (* Hidden print: matched=0.0 -> p=0.0, a_hat unchanged *)
  Q.on_print e ~d:50 ~level_volume:650 ~visible:false ~conflated:false
    ~dist_ticks:0.0 ~best_vol_own_side:650 ~best_vol_other_side:500
    ~spread_ticks:1.0 ~time_ns:1_000_000;
  assert_close "depth_match hidden" 400.0 (Q.ahead e);
  assert_close "depth_match hidden p" 0.0 (Q.prob_print_ahead e);
  (* Conflated print: matched=0.5 -> p=0.5, takes 25 *)
  Q.on_print e ~d:50 ~level_volume:650 ~visible:true ~conflated:true
    ~dist_ticks:0.0 ~best_vol_own_side:650 ~best_vol_other_side:500
    ~spread_ticks:1.0 ~time_ns:2_000_000;
  assert_close "depth_match conflated" 375.0 (Q.ahead e);
  (* Size-matched cancel of 150 at level 650: p=0.05, takes 7.5 -> 367.5 (unclamped) *)
  Q.on_cancel e ~d:150 ~level_volume:650 ~dist_ticks:0.0 ~best_vol_own_side:650
    ~best_vol_other_side:500 ~spread_ticks:1.0 ~time_ns:3_000_000;
  assert_close "size_match cancel" 367.5 (Q.ahead e);
  assert_close "size_match p" 0.05 (Q.prob_ahead e);
  (* Unmatched cancel of 100 at level 450: p=0.90, takes 90 -> 277.5, clamped to 450-100-100=250 *)
  Q.on_cancel e ~d:100 ~level_volume:450 ~dist_ticks:0.0 ~best_vol_own_side:450
    ~best_vol_other_side:500 ~spread_ticks:1.0 ~time_ns:4_000_000;
  assert_close "size_match clamp" 250.0 (Q.ahead e);
  assert_close "size_match unmatched p" 0.90 (Q.prob_ahead e)

let test_logistic_and_mlp_parity () =
  let c_mu = Array.make Q.n_features 0.0 in
  let c_sd = Array.make Q.n_features 1.0 in
  let c_w = Array.init Q.n_features (fun i -> 0.1 *. float_of_int (i + 1)) in
  let cm = Q.Logistic { mu = c_mu; sd = c_sd; w = c_w; c = -0.5 } in

  let p_mu = Array.make Q.n_print_features 0.0 in
  let p_sd = Array.make Q.n_print_features 1.0 in
  let p_w1 = Array.init Q.n_print_features (fun i -> [| 0.05 *. float_of_int (i + 1); -0.02 |]) in
  let p_b1 = [| 0.1; -0.1 |] in
  let p_w2 = [| 0.7; -0.3 |] in
  let pm = Q.Print_mlp { mu = p_mu; sd = p_sd; w1 = p_w1; b1 = p_b1; w2 = p_w2; b2 = 0.2 } in

  let e = Q.create_with_prints cm pm ~tick:100 in
  Q.join e ~level_volume:500 ~own_size:100 ~time_ns:1_000_000_000;
  Q.on_add e ~d:200;
  (* Level now 500 + 100 + 200 = 800; visible print d=100 *)
  Q.on_print e ~d:100 ~level_volume:800 ~visible:true ~conflated:false
    ~dist_ticks:1.0 ~best_vol_own_side:800 ~best_vol_other_side:400
    ~spread_ticks:2.0 ~time_ns:1_005_000_000;
  let pf = Q.print_features e in
  assert_close "pf[0] x_hat" (500.0 /. 700.0) pf.(0);
  assert_close "pf[1] d/q" (100.0 /. 800.0) pf.(1);
  assert_close "pf[2] log_d" (log1p 100.0) pf.(2);
  assert_close "pf[3] log_q" (log1p 800.0) pf.(3);
  assert_close "pf[4] matched" 1.0 pf.(4);
  assert_close "pf[5] log_age" (log1p 5.0) pf.(5);
  assert_close "pf[6] imb" (400.0 /. 1200.0) pf.(6);
  assert_close "pf[7] spread" 2.0 pf.(7);
  assert_close "pf[8] round" 1.0 pf.(8);
  assert_close "pf[9] dist" 1.0 pf.(9);
  let p_print = Q.prob_print_ahead e in
  let a_after_print = 500.0 -. p_print *. 100.0 in
  assert_close "ahead after print" a_after_print (Q.ahead e);
  (* Cancel d=200 (matches pending add) at level 700 *)
  Q.on_cancel e ~d:200 ~level_volume:700 ~dist_ticks:1.0
    ~best_vol_own_side:700 ~best_vol_other_side:400
    ~spread_ticks:2.0 ~time_ns:1_010_000_000;
  let p_cancel = Q.prob_ahead e in
  assert_close "ahead after cancel" (a_after_print -. p_cancel *. 200.0) (Q.ahead e)

let () =
  test_visible_fifo ();
  test_depth_match_and_size_match ();
  test_logistic_and_mlp_parity ();
  print_endline "test_queue_estimator: all passed"
