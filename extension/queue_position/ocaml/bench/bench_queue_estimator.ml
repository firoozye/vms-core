(* Latency and accuracy of the L2 queue-position estimators (Queue_estimator).

   Replays every probe in a label file (research/queue_position/lobster_labels.py or
   simulator/bin/queue_labels.exe output) through each model, with only the L2
   information the estimator is allowed to see, and reports
     - nanoseconds per event and per ambiguous cancel (median of repetitions), and
     - position error against the L3 truth, computed exactly as estimators.py does,
       so the OCaml and Python implementations can be checked against each other.

   Usage:
     bench_queue_estimator.exe <labels.csv> <params.txt> [repetitions]   (default 5)
   params.txt: research/queue_position/export_params_txt.py params.json params.txt *)

module Q = Queue_estimator

type rows = {
  n : int;
  t : int array; kind : int array; side : int array;
  d : int array; q : int array; size : int array; ahead : int array;
  bbv : int array; bav : int array; spread : int array; dist : int array;
}

let kind_code = function
  | "J" -> 0 | "A" -> 1 | "T" -> 2 | "C" -> 3 | "PT" -> 4 | "PC" -> 5 | "X" -> 6
  | "H" -> 8 | _ -> 7

(* columns: probe,t_ns,kind,side,price,d,q_level,probe_size,ahead,label,
            best_bid,best_bid_vol,best_ask,best_ask_vol,dist_best *)
let load path =
  let ic = open_in path in
  ignore (input_line ic);
  let acc = ref [] in
  (try
     while true do
       let f = Array.of_list (String.split_on_char ',' (input_line ic)) in
       acc := f :: !acc
     done
   with End_of_file -> ());
  close_in ic;
  let a = Array.of_list (List.rev !acc) in
  (* stable sort by (probe, t), as pandas does in estimators.py *)
  let idx = Array.init (Array.length a) Fun.id in
  let key i = (int_of_string a.(i).(0), int_of_string a.(i).(1)) in
  let keys = Array.map key idx in
  Array.stable_sort (fun i j -> compare keys.(i) keys.(j)) idx;
  let col c = Array.map (fun i -> int_of_string a.(i).(c)) idx in
  let n = Array.length idx in
  let bb = col 10 and ba = col 12 in
  { n; t = col 1; kind = Array.map (fun i -> kind_code a.(i).(2)) idx;
    side = col 3; d = col 5; q = col 6; size = col 7; ahead = col 8;
    bbv = col 11; bav = col 13; spread = Array.init n (fun i -> ba.(i) - bb.(i)); dist = col 14 }

(* ---------------------------------------------------------------- params *)

(* Plain-text parameters written by research/queue_position/export_params_txt.py:
   one line per array, "<model> <key> <rows> <cols> v1 v2 ...". No JSON library,
   so the benchmark builds with a bare OCaml toolchain (e.g. on the cluster). *)
let read_params path =
  let tbl = Hashtbl.create 32 in
  let ic = open_in path in
  (try
     while true do
       match String.split_on_char ' ' (String.trim (input_line ic)) with
       | model :: key :: rows :: cols :: vals ->
           let r = int_of_string rows and c = int_of_string cols in
           let v = Array.of_list (List.map float_of_string vals) in
           assert (Array.length v = r * c);
           Hashtbl.replace tbl (model, key) (r, c, v)
       | _ -> ()
     done
   with End_of_file -> ());
  close_in ic;
  tbl

let models params_path =
  let p = read_params params_path in
  let has m = Hashtbl.mem p (m, "mu") in
  let get m k = let _, _, v = Hashtbl.find p (m, k) in v in
  let num m k = (get m k).(0) in
  let mat m k =
    let r, c, v = Hashtbl.find p (m, k) in
    Array.init r (fun i -> Array.sub v (i * c) c) in
  let base = [
    "pessimistic", Q.Pessimistic, Q.Visible_fifo;
    "proportional", Q.Proportional, Q.Visible_fifo;
    "optimistic", Q.Optimistic, Q.Visible_fifo;
    "table", Q.Table { x_bins = get "table" "x_bins"; dq_bins = get "table" "dq_bins";
                       dist_bins = get "table" "dist_bins"; table = get "table" "table" }, Q.Visible_fifo;
    "logistic", Q.Logistic { mu = get "logistic" "mu"; sd = get "logistic" "sd";
                             w = get "logistic" "w"; c = num "logistic" "c" }, Q.Visible_fifo;
    "rff64", Q.Rff { mu = get "rff64" "mu"; sd = get "rff64" "sd"; w_rff = mat "rff64" "W";
                     b_rff = get "rff64" "b"; w = get "rff64" "w"; c = num "rff64" "c" }, Q.Visible_fifo;
    "mlp16", Q.Mlp { mu = get "mlp16" "mu"; sd = get "mlp16" "sd"; w1 = mat "mlp16" "W1";
                     b1 = get "mlp16" "b1"; w2 = get "mlp16" "W2"; b2 = num "mlp16" "b2" }, Q.Visible_fifo;
  ] in
  let mlp_cancel = Q.Mlp { mu = get "mlp16" "mu"; sd = get "mlp16" "sd"; w1 = mat "mlp16" "W1";
                           b1 = get "mlp16" "b1"; w2 = get "mlp16" "W2"; b2 = num "mlp16" "b2" } in
  let extra =
    (if has "print_logistic" then
       ["mlp+plog", mlp_cancel, Q.Print_logistic { mu = get "print_logistic" "mu"; sd = get "print_logistic" "sd";
                                                   w = get "print_logistic" "w"; c = num "print_logistic" "c" }]
     else []) @
    (if has "print_mlp16" then
       ["mlp+pmlp", mlp_cancel, Q.Print_mlp { mu = get "print_mlp16" "mu"; sd = get "print_mlp16" "sd";
                                              w1 = mat "print_mlp16" "W1"; b1 = get "print_mlp16" "b1";
                                              w2 = get "print_mlp16" "W2"; b2 = num "print_mlp16" "b2" }]
     else []) in
  base @ extra

(* ---------------------------------------------------------------- replay *)

let tick = 100.0

(* Apply row [r] to estimator [e]. Returns unit; position error is measured by the caller. *)
let apply e (r : rows) i =
  match r.kind.(i) with
  | 0 -> Q.join e ~level_volume:r.q.(i) ~own_size:r.size.(i) ~time_ns:r.t.(i)
  | 1 -> Q.on_add e ~d:r.d.(i)
  | (2 | 8) as k ->
      let buy = r.side.(i) = 1 in
      let own = if buy then r.bbv.(i) else r.bav.(i) in
      let other = if buy then r.bav.(i) else r.bbv.(i) in
      Q.on_print e ~d:r.d.(i) ~level_volume:r.q.(i) ~visible:(k = 2) ~conflated:false
        ~dist_ticks:(float_of_int r.dist.(i) /. tick) ~best_vol_own_side:own
        ~best_vol_other_side:other ~spread_ticks:(float_of_int r.spread.(i) /. tick)
        ~time_ns:r.t.(i)
  | 3 ->
      let buy = r.side.(i) = 1 in
      let own = if buy then r.bbv.(i) else r.bav.(i) in
      let other = if buy then r.bav.(i) else r.bbv.(i) in
      Q.on_cancel e ~d:r.d.(i) ~level_volume:r.q.(i)
        ~dist_ticks:(float_of_int r.dist.(i) /. tick) ~best_vol_own_side:own
        ~best_vol_other_side:other ~spread_ticks:(float_of_int r.spread.(i) /. tick)
        ~time_ns:r.t.(i)
  | 4 -> Q.on_own_fill e ~d:r.d.(i) ~level_volume:r.q.(i)
  | 5 -> Q.on_own_cancel e ~d:r.d.(i) ~level_volume:r.q.(i)
  | _ -> ()

let timed_pass e r =
  let t0 = Unix.gettimeofday () in
  for i = 0 to r.n - 1 do apply e r i done;
  Unix.gettimeofday () -. t0

let accuracy e r =
  let sum_abs = ref 0.0 and sum_rel = ref 0.0 and cnt = ref 0 in
  for i = 0 to r.n - 1 do
    let k = r.kind.(i) in
    if k >= 1 && k <= 5 then begin
      let others = float_of_int (max 1 (r.q.(i) - r.size.(i))) in
      let err = Float.abs (Q.ahead e -. float_of_int r.ahead.(i)) in
      sum_abs := !sum_abs +. err; sum_rel := !sum_rel +. err /. others; incr cnt
    end;
    apply e r i
  done;
  (!sum_abs /. float !cnt, !sum_rel /. float !cnt)

let median a = let a = Array.copy a in Array.sort compare a; a.(Array.length a / 2)

(* Feature vectors of every ambiguous cancel, as seen by [model] during a replay. *)
let collect_features model print_model r =
  let e = Q.create_with_prints model print_model ~tick:100 in
  let acc = ref [] in
  for i = 0 to r.n - 1 do
    apply e r i;
    if r.kind.(i) = 3 then acc := Array.copy (Q.features e) :: !acc
  done;
  Array.of_list (List.rev !acc)

(* Pure model cost: predict on [k] cached feature vectors, repeated; median ns per call. *)
let micro model print_model feats reps =
  let e = Q.create_with_prints model print_model ~tick:100 in
  let k = min 4096 (Array.length feats) in
  let sink = ref 0.0 in
  let one () =
    let t0 = Unix.gettimeofday () in
    for _ = 1 to 200 do
      for j = 0 to k - 1 do sink := !sink +. Q.predict_features e feats.(j) done
    done;
    (Unix.gettimeofday () -. t0) /. float (200 * k) in
  ignore (one ());
  let m = median (Array.init reps (fun _ -> one ())) in
  if !sink = 42.0 then print_string "";
  1e9 *. m

let () =
  let labels, params, reps = match Array.to_list Sys.argv |> List.tl with
    | [l; p] -> l, p, 5
    | [l; p; n] -> l, p, int_of_string n
    | _ -> prerr_endline "usage: bench_queue_estimator.exe <labels.csv> <params.txt> [reps]"; exit 2 in
  let r = load labels in
  let n_events = ref 0 and n_cancels = ref 0 in
  Array.iter (fun k -> if k >= 1 && k <= 5 then incr n_events; if k = 3 then incr n_cancels) r.kind;
  Printf.printf "%s: %d rows, %d events after join, %d ambiguous cancels\n%!"
    labels r.n !n_events !n_cancels;
  Printf.printf "%-13s %12s %14s %16s %12s %10s\n" "model" "ns/event" "ns/cancel" "ns/model call"
    "mae shares" "mae frac";
  List.iter (fun (name, model, print_model) ->
    let e = Q.create_with_prints model print_model ~tick:100 in
    ignore (timed_pass e r);                                  (* warm-up *)
    let ts = Array.init reps (fun _ -> timed_pass e r) in
    let t = median ts in
    let mae_sh, mae_fr = accuracy e r in
    let call_ns = micro model print_model (collect_features model print_model r) reps in
    Printf.printf "%-13s %12.1f %14.1f %16.1f %12.3f %10.4f\n%!" name
      (1e9 *. t /. float !n_events) (1e9 *. t /. float !n_cancels) call_ns mae_sh mae_fr)
    (models params)
