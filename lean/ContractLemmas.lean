/-
  Machine-checked core of the applicability argument, Lean 4 core library only. The paper's supplementary
  material states the theorem, the assumptions A0-A11 and their mapping to implementation checks.

  What is modelled
  * Environments, materials and populations are abstract types; values are abstract with a Boolean threshold test.
  * An obligation's judgement over the target environments (elementwise / aggregate / pooled / universal).
  * An evaluation evidence record: its population, environments, stored per-environment values, a stored pooled value
    and the latest season it used.
  * Applicability: the scope conditions of the method (equal population, environment containment, re-derivation
    only for mean-over-elements aggregates), the cut-off condition, and the authorization rule on weakening.
  * The contract decision as a function of obligation statuses.

  What is assumed (as explicit hypotheses, matching A1-A8 of the paper's supplementary material)
  * `Faithful`: what the evidence stored equals what full re-execution computes for the same population and
    environments (A0 digests, A1 locality, A2 determinism, A4 label stability).
  * `AggCongr`: a mean-over-elements aggregate depends only on the values in the aggregated environments (A6).
  * Information use: an evaluation of an environment reads at least that environment's season (A8, case ii).
-/

namespace ContractLemmas

/-! ## Judgements -/

inductive ClaimType | universal | elementwise | aggregate
  deriving DecidableEq

inductive Aggregation | meanOverElements | pooled
  deriving DecidableEq

/-- An aggregator over a list of environments; a mean over elements uses only the listed values (A6). -/
structure Aggregator (Env Val : Type) where
  agg : List Env → (Env → Val) → Val
  congr : ∀ (S : List Env) (f g : Env → Val), (∀ x, x ∈ S → f x = g x) → agg S f = agg S g

/-- Elementwise judgement: every target environment meets the threshold. -/
def elementwiseOk {Env Val : Type} (meets : Val → Bool) (S : List Env) (f : Env → Val) : Prop :=
  ∀ x, x ∈ S → meets (f x) = true

/-- Aggregate judgement over the target environments. -/
def aggregateOk {Env Val : Type} (A : Aggregator Env Val) (meets : Val → Bool) (S : List Env) (f : Env → Val) : Prop :=
  meets (A.agg S f) = true

/-! ## Evidence and the values full re-execution would compute -/

structure EvalEvidence (Env Pop Val : Type) where
  pop : Pop
  envs : List Env
  stored : Env → Val        -- per-environment values
  pooled : Val              -- a statistic computed on all of `envs` together
  infoYear : Nat            -- latest season whose labels the evidence used

/-- Full re-execution: the value of each environment, and the pooled statistic of an environment set,
    for a population (A1: an environment's value depends only on that environment and the population). -/
structure FullRun (Env Pop Val : Type) where
  value : Pop → Env → Val
  pooledValue : Pop → List Env → Val

/-- The evidence was produced from the inputs full re-execution reads (unchanged digests): its stored values are
    exactly the recomputed ones on its own scope. -/
def Faithful {Env Pop Val : Type} (F : FullRun Env Pop Val) (e : EvalEvidence Env Pop Val) : Prop :=
  (∀ x, x ∈ e.envs → e.stored x = F.value e.pop x) ∧ e.pooled = F.pooledValue e.pop e.envs

/-- The scope part of the applicability check for elementwise and aggregate claims. -/
def ScopeApplicable {Env Pop Val : Type} (claim : ClaimType) (aggr : Aggregation)
    (e : EvalEvidence Env Pop Val) (P : Pop) (V : List Env) : Prop :=
  e.pop = P ∧ (∀ x, x ∈ V → x ∈ e.envs) ∧
  (claim = ClaimType.aggregate → aggr = Aggregation.pooled → V = e.envs)

/-! ## Theorem 1: reuse (direct or re-derived) judges exactly as full re-execution -/

theorem elementwise_reuse_sound {Env Pop Val : Type} (F : FullRun Env Pop Val) (meets : Val → Bool)
    (e : EvalEvidence Env Pop Val) (P : Pop) (V : List Env)
    (hf : Faithful F e) (ha : ScopeApplicable ClaimType.elementwise Aggregation.meanOverElements e P V) :
    elementwiseOk meets V e.stored ↔ elementwiseOk meets V (F.value P) := by
  obtain ⟨hpop, hsub, _⟩ := ha
  obtain ⟨hvals, _⟩ := hf
  subst hpop
  constructor
  · intro h x hx
    have := h x hx
    rw [hvals x (hsub x hx)] at this
    exact this
  · intro h x hx
    rw [hvals x (hsub x hx)]
    exact h x hx

theorem aggregate_rederive_sound {Env Pop Val : Type} (F : FullRun Env Pop Val) (A : Aggregator Env Val)
    (meets : Val → Bool) (e : EvalEvidence Env Pop Val) (P : Pop) (V : List Env)
    (hf : Faithful F e) (ha : ScopeApplicable ClaimType.aggregate Aggregation.meanOverElements e P V) :
    aggregateOk A meets V e.stored ↔ aggregateOk A meets V (F.value P) := by
  obtain ⟨hpop, hsub, _⟩ := ha
  obtain ⟨hvals, _⟩ := hf
  subst hpop
  have : A.agg V e.stored = A.agg V (F.value e.pop) :=
    A.congr V _ _ (fun x hx => hvals x (hsub x hx))
  simp [aggregateOk, this]

/-- A pooled statistic is reused only on exactly the same environments; then it equals the recomputed one. -/
theorem pooled_reuse_sound {Env Pop Val : Type} (F : FullRun Env Pop Val) (meets : Val → Bool)
    (e : EvalEvidence Env Pop Val) (P : Pop) (V : List Env)
    (hf : Faithful F e) (ha : ScopeApplicable ClaimType.aggregate Aggregation.pooled e P V) :
    meets e.pooled = meets (F.pooledValue P V) := by
  obtain ⟨hpop, _, hsame⟩ := ha
  obtain ⟨_, hpool⟩ := hf
  have hV : V = e.envs := hsame rfl rfl
  subst hpop
  rw [hpool, hV]

/-- Without the applicability condition a pooled statistic need not transfer: there is a full run, faithful
    evidence and a proper subset of its environments on which the stored pooled value differs from the
    recomputed one. (This is why the method never re-derives pooled statistics.) -/
theorem pooled_subset_can_differ :
    ∃ (F : FullRun Nat Unit Nat) (e : EvalEvidence Nat Unit Nat) (V : List Nat),
      Faithful F e ∧ (∀ x, x ∈ V → x ∈ e.envs) ∧ e.pooled ≠ F.pooledValue () V := by
  refine ⟨⟨fun _ x => x, fun _ S => S.length⟩, ⟨(), [1, 2], fun x => x, 2, 2⟩, [1], ?_, ?_, ?_⟩
  · exact ⟨fun _ _ => rfl, rfl⟩
  · intro x hx
    simp at hx
    simp [hx]
  · decide

/-! ## Theorem 2: universal claims are monotone under taking subsets (A7) -/

theorem universal_subset {Mat : Type} (ok : Mat → Prop) (Ms Ms' : List Mat)
    (hsub : ∀ m, m ∈ Ms' → m ∈ Ms) (h : ∀ m, m ∈ Ms → ok m) : ∀ m, m ∈ Ms' → ok m :=
  fun m hm => h m (hsub m hm)

/-- Only the satisfied direction transfers: a universal claim that fails on a scope can hold on a subset
    (all violations may lie outside it), so failed universal evidence must be revalidated on a proper subset. -/
theorem failed_universal_subset_can_hold :
    ∃ (ok : Nat → Prop) (Ms Ms' : List Nat), (∀ m, m ∈ Ms' → m ∈ Ms) ∧
      ¬ (∀ m, m ∈ Ms → ok m) ∧ (∀ m, m ∈ Ms' → ok m) := by
  refine ⟨fun m => m = 1, [1, 2], [1], ?_, ?_, ?_⟩
  · intro m hm
    simp at hm
    simp [hm]
  · intro h
    have := h 2 (by simp)
    omega
  · intro m hm
    simpa using hm

/-! ## Theorem 3: the cut-off pause is sound (A8, case ii) -/

/-- An evaluation that scores environment `x` uses information at least up to `x`'s season. -/
def ReadsSeason {Env Pop Val : Type} (season : Env → Nat) (e : EvalEvidence Env Pop Val) : Prop :=
  ∀ x, x ∈ e.envs → season x ≤ e.infoYear

/-- If a target environment lies after the cut-off, no evaluation that scores the target environments is admissible:
    full re-execution cannot produce admissible evidence either, so pausing is the same decision. -/
theorem cutoff_unrecoverable {Env Pop Val : Type} (season : Env → Nat) (cutoff : Nat) (V : List Env)
    (x : Env) (hx : x ∈ V) (late : cutoff < season x)
    (e : EvalEvidence Env Pop Val) (covers : ∀ y, y ∈ V → y ∈ e.envs) (reads : ReadsSeason season e) :
    ¬ e.infoYear ≤ cutoff := by
  intro hle
  have h1 : season x ≤ e.infoYear := reads x (covers x hx)
  exact Nat.lt_irrefl _ (Nat.lt_of_lt_of_le late (Nat.le_trans h1 hle))

/-! ## Theorem 4: authorization -- a weakening triggered by an evaluation result is never legal -/

inductive Category | noSemantic | implementation | strengthening | requirement | scope | goal | weakening | policy
  deriving DecidableEq

inductive Trigger | preEvaluation | evaluationResult
  deriving DecidableEq

structure Change where
  category : Category
  retiresReplacedGoalObligation : Bool   -- removes an obligation of a goal being replaced

structure Request where
  authorized : List Category
  trigger : Trigger
  goalOwnerApproval : Bool

/-- The authorization rule for one weakening change (simplified from evolution/authorization.py: the declared-floor
    case is modelled by `declaredFloorOk`). -/
def weakeningOk (r : Request) (goalApproved : Bool) (declaredFloorOk : Bool) (c : Change) : Bool :=
  if r.trigger = Trigger.evaluationResult then false
  else if goalApproved && c.retiresReplacedGoalObligation then true
  else declaredFloorOk

def legal (r : Request) (goalApproved : Bool) (declaredFloorOk : Change → Bool) (cs : List Change) : Bool :=
  cs.all (fun c => r.authorized.contains c.category) &&
  cs.all (fun c => c.category != Category.weakening || weakeningOk r goalApproved (declaredFloorOk c) c)

theorem weakening_after_result_illegal (r : Request) (goalApproved : Bool) (declaredFloorOk : Change → Bool)
    (cs : List Change) (c : Change) (hc : c ∈ cs) (hw : c.category = Category.weakening)
    (ht : r.trigger = Trigger.evaluationResult) :
    legal r goalApproved declaredFloorOk cs = false := by
  have hfalse : (c.category != Category.weakening || weakeningOk r goalApproved (declaredFloorOk c) c) = false := by
    simp [hw, weakeningOk, ht]
  have hall : cs.all (fun c => c.category != Category.weakening ||
      weakeningOk r goalApproved (declaredFloorOk c) c) = false := by
    rw [List.all_eq_false]
    exact ⟨c, hc, by rw [hfalse]; decide⟩
  simp [legal, hall]

/-! ## Theorem 5: equal obligation statuses give equal contract decisions -/

inductive Status | met | notMet | unknown | missing
  deriving DecidableEq

inductive Decision | accept | stop | defer
  deriving DecidableEq

/-- The decision of `harness/acceptance.decide` with the benchmark failure policy
    (not met → stop; unknown or missing → defer). -/
def decide (ss : List Status) : Decision :=
  if ss.all (· == Status.met) then Decision.accept
  else if ss.any (· == Status.notMet) then Decision.stop
  else Decision.defer

theorem same_statuses_same_decision {Ob : Type} (obs : List Ob) (statusM statusF : Ob → Status)
    (h : ∀ o, o ∈ obs → statusM o = statusF o) : decide (obs.map statusM) = decide (obs.map statusF) := by
  have : obs.map statusM = obs.map statusF := List.map_congr_left h
  rw [this]

/-- Soundness (Theorem 1 of the paper), at the level of decisions: if the incremental statuses equal the full
    re-execution statuses (Cases 1-5) and the incremental decision is accept, so is the full one. -/
theorem soundness {Ob : Type} (obs : List Ob) (statusM statusF : Ob → Status)
    (h : ∀ o, o ∈ obs → statusM o = statusF o) (hacc : decide (obs.map statusM) = Decision.accept) :
    decide (obs.map statusF) = Decision.accept := by
  rw [← same_statuses_same_decision obs statusM statusF h]
  exact hacc

/-! ## A concrete aggregator satisfies the congruence assumption (A6 is not vacuous) -/

/-- Sum over the listed environments (a mean over elements is this sum divided by the list length, which does not
    depend on the values). -/
def sumAgg {Env : Type} : Aggregator Env Int where
  agg S f := (S.map f).foldl (· + ·) 0
  congr S f g h := by
    show (S.map f).foldl (· + ·) 0 = (S.map g).foldl (· + ·) 0
    rw [List.map_congr_left h]

end ContractLemmas
