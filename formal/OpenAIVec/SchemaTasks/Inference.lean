import Lean

namespace OpenAIVec.SchemaTasks

def enumMinimum : Nat := 1
def enumMaximum : Nat := 24
def feedbackLimit : Nat := 5

private def lower (letter : Char) : Bool :=
  'a' ≤ letter && letter ≤ 'z'

private def upper (letter : Char) : Bool :=
  'A' ≤ letter && letter ≤ 'Z'

private def digit (letter : Char) : Bool :=
  '0' ≤ letter && letter ≤ '9'

private def fieldTail : List Char → Bool
  | [] => true
  | ['_'] => false
  | '_' :: next :: rest => (lower next || digit next) && fieldTail rest
  | letter :: rest => (lower letter || digit letter) && fieldTail rest

def fieldNameAllowed (name : String) : Bool :=
  match name.toList with
  | first :: rest => lower first && name != "model_config" && fieldTail rest
  | [] => false

def classNameAllowed (name : String) : Bool :=
  match name.toList with
  | first :: rest => upper first && rest.all (fun letter => lower letter || upper letter || digit letter)
  | [] => false

theorem configuration_field_reserved : fieldNameAllowed "model_config" = false := by decide

theorem newline_is_not_an_identifier :
    fieldNameAllowed "state\n" = false ∧ classNameAllowed "State\n" = false := by decide

theorem name_separator_rules :
    fieldNameAllowed "state_2" = true ∧ fieldNameAllowed "state__2" = false ∧
      fieldNameAllowed "state_" = false := by decide

def rawEnumCountAllowed (values : List String) : Prop :=
  enumMinimum ≤ values.length ∧ values.length ≤ enumMaximum

def enumChoices (values : List String) : List String := values.eraseDups

/-- The characters Python treats as whitespace when testing whether labels are blank. -/
private def pythonWhitespace (character : Char) : Bool :=
  let code := character.toNat
  (9 ≤ code && code ≤ 13) || (28 ≤ code && code ≤ 32) ||
  (8192 ≤ code && code ≤ 8202) || [133, 160, 5760, 8232, 8233, 8239, 8287, 12288].contains code

def nonBlank (value : String) : Bool :=
  value.toList.any (fun character => !pythonWhitespace character)

def enumSpecAllowed (name : String) (values : List String) : Prop :=
  classNameAllowed name = true ∧ rawEnumCountAllowed values ∧
    ∀ value ∈ values, nonBlank value = true

theorem enum_membership_preserved {values : List String} {value : String} :
    value ∈ enumChoices values ↔ value ∈ values :=
  List.mem_eraseDups

theorem enum_keeps_first_seen_exact_values :
    enumChoices ["ok", "OK", "in progress", "ok", "Ok", "OK"] =
      ["ok", "OK", "in progress", "Ok"] := by decide

theorem enum_limit_applies_before_deduplication :
    ¬ rawEnumCountAllowed (List.replicate 25 "same") ∧
      rawEnumCountAllowed (List.replicate 24 "same") ∧
      enumChoices (List.replicate 25 "same") = ["same"] := by
  unfold rawEnumCountAllowed enumMinimum enumMaximum
  decide

def validObjectHeader (className : String) (fieldNames : List String) : Prop :=
  classNameAllowed className = true ∧ fieldNames ≠ [] ∧ fieldNames.Nodup ∧
    ∀ name ∈ fieldNames, fieldNameAllowed name = true

theorem object_requires_unique_named_fields {className : String} {fieldNames : List String}
    (valid : validObjectHeader className fieldNames) :
    fieldNames ≠ [] ∧ fieldNames.Nodup ∧ ∀ name ∈ fieldNames, fieldNameAllowed name = true :=
  valid.2

inductive FieldKind where
  | string | integer | real | boolean | enum | object
  | stringArray | integerArray | realArray | booleanArray | enumArray | objectArray
  deriving DecidableEq

/-- Finite bounds use rational values. A single constructor represents a NaN or
either infinity because all three are rejected as declared bounds. -/
inductive Bound where
  | finite (number : Rat)
  | nonfinite

def admissibleBound (whole : Bool) : Bound → Prop
  | .finite number => whole = true → number.den = 1
  | .nonfinite => False

def orderedBounds (minimum maximum : Option Bound) : Prop :=
  match minimum, maximum with
  | some (.finite lower), some (.finite upper) => lower ≤ upper
  | _, _ => True

structure FieldOptions where
  kind : FieldKind
  hasEnumSpec : Bool := false
  hasObjectSpec : Bool := false
  minimum : Option Bound := none
  maximum : Option Bound := none
  expectedBoolean : Option Bool := none

/-- This checks the local kind/option combination. Enum content and nested object
fields are checked independently at the corresponding object or enum node. -/
def validFieldOptions (option : FieldOptions) : Prop :=
  (option.hasEnumSpec = true ↔ option.kind = .enum ∨ option.kind = .enumArray) ∧
  (option.hasObjectSpec = true ↔ option.kind = .object ∨ option.kind = .objectArray) ∧
  (∀ bound, bound ∈ option.minimum ∨ bound ∈ option.maximum →
    (option.kind = .integer ∨ option.kind = .real) ∧ admissibleBound (option.kind == .integer) bound) ∧
  orderedBounds option.minimum option.maximum ∧
  (option.expectedBoolean.isSome → option.kind = .boolean)

theorem enum_requires_enum_spec {option : FieldOptions} (valid : validFieldOptions option)
    (kind : option.kind = .enum ∨ option.kind = .enumArray) : option.hasEnumSpec = true :=
  valid.1.mpr kind

theorem object_requires_nested_spec {option : FieldOptions} (valid : validFieldOptions option)
    (kind : option.kind = .object ∨ option.kind = .objectArray) : option.hasObjectSpec = true :=
  valid.2.1.mpr kind

theorem bound_requires_numeric_scalar {option : FieldOptions} {bound : Bound} (valid : validFieldOptions option)
    (present : bound ∈ option.minimum ∨ bound ∈ option.maximum) :
    option.kind = .integer ∨ option.kind = .real :=
  (valid.2.2.1 bound present).1

theorem nonfinite_bound_rejected {option : FieldOptions} (valid : validFieldOptions option)
    (present : .nonfinite ∈ option.minimum ∨ .nonfinite ∈ option.maximum) : False :=
  (valid.2.2.1 _ present).2

theorem integer_bound_is_whole {option : FieldOptions} {number : Rat} (valid : validFieldOptions option)
    (integer : option.kind = .integer)
    (present : .finite number ∈ option.minimum ∨ .finite number ∈ option.maximum) : number.den = 1 := by
  apply (valid.2.2.1 _ present).2
  simp [integer]

theorem reversed_numeric_bounds_rejected {option : FieldOptions} {minimum maximum : Rat}
    (valid : validFieldOptions option) (lower : option.minimum = some (.finite minimum))
    (upper : option.maximum = some (.finite maximum)) : minimum ≤ maximum := by
  simpa [orderedBounds, lower, upper] using valid.2.2.2.1

theorem fixed_boolean_requires_boolean_scalar {option : FieldOptions} (valid : validFieldOptions option)
    (present : option.expectedBoolean.isSome = true) : option.kind = .boolean :=
  valid.2.2.2.2 present

def recentFeedback (messages : List String) : List String :=
  messages.drop (messages.length - feedbackLimit)

theorem bounded_feedback (messages : List String) : (recentFeedback messages).length ≤ feedbackLimit := by
  simp only [recentFeedback, List.length_drop]
  omega

/-- One result per inference attempt after the separate transport retry policy
has finished. A structural correction can consume another inference attempt. -/
inductive InferenceReply (α : Type) where
  | valid (schema : α)
  | correction (reason : String)
  | terminal (error : String)

inductive InferenceOutcome (α : Type) where
  | success (schema : α)
  | exhausted
  | failure (error : String)

def infer {α : Type} : Nat → List (InferenceReply α) → Nat × InferenceOutcome α
  | 0, _ | _, [] => (0, .exhausted)
  | _ + 1, .valid schema :: _ => (1, .success schema)
  | _ + 1, .terminal error :: _ => (1, .failure error)
  | limit + 1, .correction _ :: replies =>
    let (used, outcome) := infer limit replies
    (used + 1, outcome)

theorem attempt_budget {α : Type} (limit : Nat) (replies : List (InferenceReply α)) :
    (infer limit replies).1 ≤ limit := by
  induction limit generalizing replies with
  | zero => simp [infer]
  | succ limit ih =>
    cases replies with
    | nil => simp [infer]
    | cons head tail =>
      cases head <;> simp [infer]
      exact ih tail

theorem zero_attempts_when_budget_is_zero {α : Type} (replies : List (InferenceReply α)) :
    infer 0 replies = (0, .exhausted) := rfl

theorem terminal_failure_stops {α : Type} (limit : Nat) (error : String) (replies : List (InferenceReply α)) :
    infer (limit + 1) (.terminal error :: replies) = (1, .failure error) := rfl

theorem successful_inference_stops {α : Type} (limit : Nat) (schema : α) (replies : List (InferenceReply α)) :
    infer (limit + 1) (.valid schema :: replies) = (1, .success schema) := rfl

theorem correction_counts_as_attempt {α : Type} (limit : Nat) (reason : String)
    (replies : List (InferenceReply α)) :
    (infer (limit + 1) (.correction reason :: replies)).1 = (infer limit replies).1 + 1 := rfl

end OpenAIVec.SchemaTasks
