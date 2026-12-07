(** L2 queue-position estimator for one resting order (hot path).

    Unverified research code: it lives in [vms_strategies] and cannot reach the
    extracted verified kernel. Mirrors [research/queue_position/estimators.py];
    the two must apply the same update rules so offline accuracy carries over.

    The estimator sees only L2 information: level volume, size of each change,
    whether a trade printed, plus the trader's own fills. Per event it does a
    constant amount of work and does not allocate. *)

(** Model deciding P(an ambiguous cancel was ahead of us). *)
type model =
  | Pessimistic                          (** cancels never ahead *)
  | Proportional                         (** P = estimated fraction of other volume ahead *)
  | Optimistic                           (** cancels always ahead *)
  | Size_match of { p_matched : float; p_unmatched : float }
                                         (** 2-constant size-match rule *)
  | Table of { x_bins : float array; dq_bins : float array; dist_bins : float array;
               table : float array }
  | Logistic of { mu : float array; sd : float array; w : float array; c : float }
  | Rff of { mu : float array; sd : float array; w_rff : float array array;  (** n_features x dim *)
             b_rff : float array; w : float array; c : float }               (** w: raw then rff weights *)
  | Mlp of { mu : float array; sd : float array; w1 : float array array;     (** n_features x hidden *)
             b1 : float array; w2 : float array; b2 : float }

(** Model deciding P(a trade print at our price came from ahead of us). *)
type print_model =
  | Visible_fifo                         (** visible trades from front (phi = 1); hidden ignored *)
  | Phi_const of float                   (** every print takes fixed share phi from ahead *)
  | Depth_match                          (** matched=1.0 on visible, 0.0 on hidden, 0.5 conflated *)
  | Print_logistic of { mu : float array; sd : float array; w : float array; c : float }
  | Print_mlp of { mu : float array; sd : float array; w1 : float array array;
                   b1 : float array; w2 : float array; b2 : float }

val n_features : int
(** 11: x_hat, match, pending_frac, d_over_q, log_q, dist_ticks, log_age,
    imb_toward, spread_ticks, log_size, round_lot (same order as the Python code). *)

val n_print_features : int
(** 10: x_hat, d_over_q, log_d, log_q, matched, log_age, imb_toward,
    spread_ticks, round_lot, dist_ticks (same order as the Python code). *)

type t

val create : model -> tick:int -> t
(** One estimator per resting order, using [Visible_fifo] for prints. Reuse with [join]. *)

val create_with_prints : model -> print_model -> tick:int -> t
(** One estimator per resting order with explicit cancel and print models. Reuse with [join]. *)

val join : t -> level_volume:int -> own_size:int -> time_ns:int -> unit
(** Order enters the level; [level_volume] is the volume before it joined. *)

val on_add : t -> d:int -> unit
(** Another order added [d] at our level (goes behind us). *)

val on_trade : t -> d:int -> level_volume:int -> unit
(** Visible trade of [d] at our level, not against us. [level_volume] before the trade. *)

val on_print :
  t -> d:int -> level_volume:int -> visible:bool -> conflated:bool ->
  dist_ticks:float -> best_vol_own_side:int -> best_vol_other_side:int ->
  spread_ticks:float -> time_ns:int -> unit
(** Trade print of [d] at our price (visible depth-reducing or hidden execution), not against us. *)

val on_cancel :
  t -> d:int -> level_volume:int -> dist_ticks:float -> best_vol_own_side:int ->
  best_vol_other_side:int -> spread_ticks:float -> time_ns:int -> unit
(** Volume [d] left our level without a trade: the ambiguous case. *)

val on_own_fill : t -> d:int -> level_volume:int -> unit
(** We were (partially) filled: we were at the front. *)

val on_own_cancel : t -> d:int -> level_volume:int -> unit
(** We cancelled [d] of our own order (keeps our place in the queue). *)

val ahead : t -> float
(** Current estimate of the volume ahead of us. *)

val prob_ahead : t -> float
(** Probability returned by the cancel model at the last cancel (for diagnostics). *)

val prob_print_ahead : t -> float
(** Probability returned by the print model at the last print (for diagnostics). *)

val features : t -> float array
(** Feature vector of the last cancel (length [n_features]); for diagnostics and benchmarks. *)

val print_features : t -> float array
(** Feature vector of the last print (length [n_print_features]); for diagnostics and benchmarks. *)

val predict_features : t -> float array -> float
(** Cancel model probability for a given feature vector, without touching the estimator state.
    For benchmarks only. *)

val predict_print_features : t -> float array -> float
(** Print model probability for a given feature vector, without touching the estimator state.
    For benchmarks only. *)
