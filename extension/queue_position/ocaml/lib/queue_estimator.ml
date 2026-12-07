(* L2 queue-position estimator. See queue_estimator.mli. *)

type model =
  | Pessimistic
  | Proportional
  | Optimistic
  | Size_match of { p_matched : float; p_unmatched : float }
  | Table of { x_bins : float array; dq_bins : float array; dist_bins : float array;
               table : float array }
  | Logistic of { mu : float array; sd : float array; w : float array; c : float }
  | Rff of { mu : float array; sd : float array; w_rff : float array array;
             b_rff : float array; w : float array; c : float }
  | Mlp of { mu : float array; sd : float array; w1 : float array array;
             b1 : float array; w2 : float array; b2 : float }

type print_model =
  | Visible_fifo
  | Phi_const of float
  | Depth_match
  | Print_logistic of { mu : float array; sd : float array; w : float array; c : float }
  | Print_mlp of { mu : float array; sd : float array; w1 : float array array;
                   b1 : float array; w2 : float array; b2 : float }

let n_features = 11
let n_print_features = 10
let pending_cap = 32

type t = {
  model : model;
  print_model : print_model;
  mutable a_hat : float;
  mutable own_size : int;
  mutable t_join : int;
  (* sizes of adds seen since we joined, for size matching (ring buffer, no allocation) *)
  pending : int array;
  mutable n_pending : int;
  mutable pending_vol : int;
  (* scratch space *)
  f : float array;
  z : float array;
  inv_sd : float array;   (* 1 / sd, so standardising multiplies instead of divides *)
  h : float array;
  pf : float array;
  pz : float array;
  p_inv_sd : float array;
  ph : float array;
  mutable last_p : float;
  mutable last_print_p : float;
}

let create_with_prints model print_model ~tick =
  ignore tick;
  let hidden = match model with
    | Mlp m -> Array.length m.b1
    | Rff r -> Array.length r.b_rff
    | _ -> 0 in
  let p_hidden = match print_model with
    | Print_mlp m -> Array.length m.b1
    | _ -> 0 in
  { model; print_model; a_hat = 0.0; own_size = 0; t_join = 0;
    pending = Array.make pending_cap 0; n_pending = 0; pending_vol = 0;
    f = Array.make n_features 0.0; z = Array.make n_features 0.0;
    inv_sd = (match model with
      | Logistic m -> Array.map (fun s -> 1.0 /. s) m.sd
      | Rff m -> Array.map (fun s -> 1.0 /. s) m.sd
      | Mlp m -> Array.map (fun s -> 1.0 /. s) m.sd
      | _ -> Array.make n_features 1.0);
    h = Array.make (max 1 hidden) 0.0;
    pf = Array.make n_print_features 0.0; pz = Array.make n_print_features 0.0;
    p_inv_sd = (match print_model with
      | Print_logistic m -> Array.map (fun s -> 1.0 /. s) m.sd
      | Print_mlp m -> Array.map (fun s -> 1.0 /. s) m.sd
      | _ -> Array.make n_print_features 1.0);
    ph = Array.make (max 1 p_hidden) 0.0;
    last_p = 0.0; last_print_p = 0.0 }

let create model ~tick = create_with_prints model Visible_fifo ~tick

let join t ~level_volume ~own_size ~time_ns =
  t.a_hat <- float_of_int level_volume;
  t.own_size <- own_size;
  t.t_join <- time_ns;
  t.n_pending <- 0;
  t.pending_vol <- 0

let clamp t ~level_after =
  let hi = float_of_int (max 0 (level_after - t.own_size)) in
  if t.a_hat < 0.0 then t.a_hat <- 0.0;
  if t.a_hat > hi then t.a_hat <- hi

let on_add t ~d =
  if t.n_pending < pending_cap then begin
    t.pending.(t.n_pending) <- d;
    t.n_pending <- t.n_pending + 1
  end else begin
    (* drop the oldest: shift is cheap at this size *)
    Array.blit t.pending 1 t.pending 0 (pending_cap - 1);
    t.pending.(pending_cap - 1) <- d
  end;
  t.pending_vol <- t.pending_vol + d

let on_trade t ~d ~level_volume =
  t.a_hat <- t.a_hat -. float_of_int d;
  clamp t ~level_after:(level_volume - d)

let on_own_fill t ~d ~level_volume =
  t.a_hat <- 0.0;
  t.own_size <- t.own_size - d;
  clamp t ~level_after:(level_volume - d)

let on_own_cancel t ~d ~level_volume =
  t.own_size <- t.own_size - d;
  clamp t ~level_after:(level_volume - d)

(* Index of a pending add of exactly size d, or -1. Plain loop: no closure allocation. *)
let find_pending t d =
  let i = ref 0 and found = ref (-1) in
  while !found < 0 && !i < t.n_pending do
    if Array.unsafe_get t.pending !i = d then found := !i;
    incr i
  done;
  !found

let remove_pending t i =
  Array.blit t.pending (i + 1) t.pending i (t.n_pending - i - 1);
  t.n_pending <- t.n_pending - 1

let sigmoid s =
  if s >= 0.0 then 1.0 /. (1.0 +. exp (-. s))
  else let e = exp s in e /. (1.0 +. e)

(* Number of bin edges strictly below x (numpy.searchsorted, side="left"). *)
let bin (bins : float array) (x : float) =
  let n = Array.length bins in
  let i = ref 0 in
  while !i < n && x > Array.unsafe_get bins !i do incr i done;
  !i

let standardise ~f ~mu ~inv_sd ~z ~n =
  for i = 0 to n - 1 do
    Array.unsafe_set z i ((Array.unsafe_get f i -. Array.unsafe_get mu i) *. Array.unsafe_get inv_sd i)
  done

let eval_logistic ~z ~w ~c ~n =
  let s = ref c in
  for i = 0 to n - 1 do
    s := !s +. Array.unsafe_get w i *. Array.unsafe_get z i
  done;
  sigmoid !s

let eval_mlp ~z ~w1 ~b1 ~w2 ~b2 ~h ~n =
  let hidden = Array.length b1 in
  Array.blit b1 0 h 0 hidden;
  for i = 0 to n - 1 do
    let zi = Array.unsafe_get z i and row = Array.unsafe_get w1 i in
    for j = 0 to hidden - 1 do
      Array.unsafe_set h j (Array.unsafe_get h j +. zi *. Array.unsafe_get row j)
    done
  done;
  let s = ref b2 in
  for j = 0 to hidden - 1 do
    let a = Array.unsafe_get h j in
    if a > 0.0 then s := !s +. Array.unsafe_get w2 j *. a
  done;
  sigmoid !s

let predict t =
  let f = t.f in
  match t.model with
  | Pessimistic -> 0.0
  | Optimistic -> 1.0
  | Proportional -> f.(0)
  | Size_match m -> if f.(1) > 0.5 then m.p_matched else m.p_unmatched
  | Table m ->
      let i = ((bin m.x_bins f.(0) * 2 + (if f.(1) > 0.5 then 1 else 0)) * 9)
              + bin m.dq_bins f.(3) * 3 + bin m.dist_bins f.(5) in
      m.table.(i)
  | Logistic m ->
      standardise ~f ~mu:m.mu ~inv_sd:t.inv_sd ~z:t.z ~n:n_features;
      eval_logistic ~z:t.z ~w:m.w ~c:m.c ~n:n_features
  | Rff m ->
      standardise ~f ~mu:m.mu ~inv_sd:t.inv_sd ~z:t.z ~n:n_features;
      let dim = Array.length m.b_rff in
      let scale = sqrt (2.0 /. float_of_int dim) in
      let h = t.h and z = t.z in
      Array.blit m.b_rff 0 h 0 dim;
      (* row-major accumulation: h += z_i * W_i, contiguous in j *)
      for i = 0 to n_features - 1 do
        let zi = Array.unsafe_get z i and row = Array.unsafe_get m.w_rff i in
        for j = 0 to dim - 1 do
          Array.unsafe_set h j (Array.unsafe_get h j +. zi *. Array.unsafe_get row j)
        done
      done;
      let s = ref m.c in
      for i = 0 to n_features - 1 do s := !s +. Array.unsafe_get m.w i *. Array.unsafe_get z i done;
      for j = 0 to dim - 1 do
        s := !s +. Array.unsafe_get m.w (n_features + j) *. scale *. cos (Array.unsafe_get h j)
      done;
      sigmoid !s
  | Mlp m ->
      standardise ~f ~mu:m.mu ~inv_sd:t.inv_sd ~z:t.z ~n:n_features;
      eval_mlp ~z:t.z ~w1:m.w1 ~b1:m.b1 ~w2:m.w2 ~b2:m.b2 ~h:t.h ~n:n_features

let predict_print t =
  let pf = t.pf in
  match t.print_model with
  | Visible_fifo -> 1.0
  | Phi_const phi -> phi
  | Depth_match -> pf.(4)
  | Print_logistic m ->
      standardise ~f:pf ~mu:m.mu ~inv_sd:t.p_inv_sd ~z:t.pz ~n:n_print_features;
      eval_logistic ~z:t.pz ~w:m.w ~c:m.c ~n:n_print_features
  | Print_mlp m ->
      standardise ~f:pf ~mu:m.mu ~inv_sd:t.p_inv_sd ~z:t.pz ~n:n_print_features;
      eval_mlp ~z:t.pz ~w1:m.w1 ~b1:m.b1 ~w2:m.w2 ~b2:m.b2 ~h:t.ph ~n:n_print_features

let on_print t ~d ~level_volume ~visible ~conflated ~dist_ticks
    ~best_vol_own_side ~best_vol_other_side ~spread_ticks ~time_ns =
  match t.print_model with
  | Visible_fifo ->
      if visible then begin
        t.last_print_p <- 1.0;
        t.a_hat <- t.a_hat -. float_of_int d;
        clamp t ~level_after:(level_volume - d)
      end
  | _ ->
      let others = float_of_int (max 1 (level_volume - t.own_size)) in
      let fd = float_of_int d in
      let matched = if conflated then 0.5 else if visible then 1.0 else 0.0 in
      let pf = t.pf in
      pf.(0) <- t.a_hat /. others;
      pf.(1) <- fd /. float_of_int (max 1 level_volume);
      pf.(2) <- log1p fd;
      pf.(3) <- log1p (float_of_int level_volume);
      pf.(4) <- matched;
      pf.(5) <- log1p (float_of_int (time_ns - t.t_join) /. 1e6);
      pf.(6) <- float_of_int (best_vol_own_side - best_vol_other_side)
                /. float_of_int (max 1 (best_vol_own_side + best_vol_other_side));
      pf.(7) <- Float.min 10.0 spread_ticks;
      pf.(8) <- (if d mod 100 = 0 then 1.0 else 0.0);
      pf.(9) <- Float.min 10.0 (Float.max (-2.0) dist_ticks);
      let p = predict_print t in
      t.last_print_p <- p;
      t.a_hat <- t.a_hat -. p *. fd;
      let level_after = if visible then level_volume - d else level_volume in
      clamp t ~level_after

let on_cancel t ~d ~level_volume ~dist_ticks ~best_vol_own_side ~best_vol_other_side
    ~spread_ticks ~time_ns =
  let others = float_of_int (max 1 (level_volume - t.own_size)) in
  let fd = float_of_int d in
  let k = find_pending t d in
  let f = t.f in
  f.(0) <- t.a_hat /. others;
  f.(1) <- (if k >= 0 then 1.0 else 0.0);
  f.(2) <- Float.min 1.0 (float_of_int t.pending_vol /. others);
  f.(3) <- fd /. float_of_int (max 1 level_volume);
  f.(4) <- log1p (float_of_int level_volume);
  f.(5) <- Float.min 10.0 (Float.max (-2.0) dist_ticks);
  f.(6) <- log1p (float_of_int (time_ns - t.t_join) /. 1e6);
  f.(7) <- float_of_int (best_vol_own_side - best_vol_other_side)
           /. float_of_int (max 1 (best_vol_own_side + best_vol_other_side));
  f.(8) <- Float.min 10.0 spread_ticks;
  f.(9) <- log1p (float_of_int t.own_size);
  f.(10) <- (if d mod 100 = 0 then 1.0 else 0.0);
  let p = predict t in
  t.last_p <- p;
  t.a_hat <- t.a_hat -. p *. fd;
  if k >= 0 then begin
    remove_pending t k;
    t.pending_vol <- t.pending_vol - d
  end;
  clamp t ~level_after:(level_volume - d)

let ahead t = t.a_hat
let prob_ahead t = t.last_p
let prob_print_ahead t = t.last_print_p
let features t = t.f
let print_features t = t.pf
let predict_features t f =
  Array.blit f 0 t.f 0 n_features;
  predict t
let predict_print_features t pf =
  Array.blit pf 0 t.pf 0 n_print_features;
  predict_print t
