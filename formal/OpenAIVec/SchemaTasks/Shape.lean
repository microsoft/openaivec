import Lean

namespace OpenAIVec.SchemaTasks

/-- Values after decoding and conversion to the declared response types. Object keys
are modeled as a finite list and lookup uses exact string equality. -/
inductive Value where
  | null
  | text (value : String)
  | integer (value : Int)
  | real (value : Rat)
  | boolean (value : Bool)
  | array (values : List Value)
  | object (fields : List (String × Value))

/-- The field flag records whether the key is required. The shape of its value
independently records whether it may contain null. -/
inductive Shape where
  | null
  | text (choices : Option (List String) := none)
  | integer (minimum maximum : Option Int := none)
  | real (minimum maximum : Option Int := none)
  | boolean (expected : Option Bool := none)
  | array (items : Shape)
  | object (fields : List (String × Bool × Shape))
  | union (options : List Shape)

mutual
  inductive Accepts : Shape → Value → Prop where
    | null : Accepts .null .null
    | text {choices} (value : String) (choice : ∀ allowed ∈ choices, value ∈ allowed) :
        Accepts (.text choices) (.text value)
    | integer {minimum maximum} (value : Int)
        (lower : ∀ bound ∈ minimum, bound ≤ value) (upper : ∀ bound ∈ maximum, value ≤ bound) :
        Accepts (.integer minimum maximum) (.integer value)
    | real {minimum maximum} (value : Rat)
        (lower : ∀ (bound : Int), bound ∈ minimum → (bound : Rat) ≤ value)
        (upper : ∀ (bound : Int), bound ∈ maximum → value ≤ (bound : Rat)) :
        Accepts (.real minimum maximum) (.real value)
    | boolean {expected} (value : Bool) (fixed : ∀ choice ∈ expected, value = choice) :
        Accepts (.boolean expected) (.boolean value)
    | array {items values} (elements : ∀ value ∈ values, Accepts items value) :
        Accepts (.array items) (.array values)
    | object {fields values}
        (known : ∀ entry ∈ values, ∃ field ∈ fields, field.1 = entry.1)
        (validated : ∀ field ∈ fields, AcceptsField field (values.lookup field.1)) :
        Accepts (.object fields) (.object values)
    | union {options value} (shape : Shape) (member : shape ∈ options) (accepted : Accepts shape value) :
        Accepts (.union options) value

  inductive AcceptsField : String × Bool × Shape → Option Value → Prop where
    | omitted (name : String) (shape : Shape) : AcceptsField (name, false, shape) none
    | present {name required shape value} (accepted : Accepts shape value) :
        AcceptsField (name, required, shape) (some value)
end

theorem unknown_key_rejected {fields : List (String × Bool × Shape)} {entries : List (String × Value)}
    {entry : String × Value} (present : entry ∈ entries) (unknown : ∀ field ∈ fields, field.1 ≠ entry.1) :
    ¬ Accepts (.object fields) (.object entries) := by
  intro accepted
  cases accepted with
  | object known _ =>
    obtain ⟨field, member, same⟩ := known entry present
    exact unknown field member same

theorem required_key_present {fields : List (String × Bool × Shape)} {entries : List (String × Value)}
    {key : String} {shape : Shape} (accepted : Accepts (.object fields) (.object entries))
    (required : (key, true, shape) ∈ fields) :
    ∃ value, entries.lookup key = some value ∧ Accepts shape value := by
  cases accepted with
  | object _ checked =>
    have checkedField : AcceptsField (key, true, shape) (entries.lookup key) := checked _ required
    cases found : entries.lookup key with
    | none => rw [found] at checkedField; cases checkedField
    | some value =>
      rw [found] at checkedField
      cases checkedField with
      | present accepted => exact ⟨value, rfl, accepted⟩

def nullable (shape : Shape) : Shape := .union [shape, .null]

theorem nullable_accepts_null (shape : Shape) : Accepts (nullable shape) .null :=
  .union .null (by simp) .null

theorem required_nullable_present {fields : List (String × Bool × Shape)} {entries : List (String × Value)}
    {key : String} {shape : Shape} (accepted : Accepts (.object fields) (.object entries))
    (required : (key, true, nullable shape) ∈ fields) : (entries.lookup key).isSome = true := by
  obtain ⟨value, found, _⟩ := required_key_present accepted required
  simp [found]

theorem array_elements_validated {items : Shape} {values : List Value} {value : Value}
    (accepted : Accepts (.array items) (.array values)) (member : value ∈ values) :
    Accepts items value := by
  cases accepted with
  | array elements => exact elements value member

theorem numeric_bounds_inclusive {minimum maximum value : Int} :
    Accepts (.integer (some minimum) (some maximum)) (.integer value) ↔ minimum ≤ value ∧ value ≤ maximum := by
  constructor
  · intro accepted
    cases accepted with
    | integer _ lower upper => exact ⟨lower _ (by simp), upper _ (by simp)⟩
  · rintro ⟨lower, upper⟩
    exact .integer value (by simpa) (by simpa)

theorem real_bounds_inclusive {minimum maximum : Int} {value : Rat} :
    Accepts (.real (some minimum) (some maximum)) (.real value) ↔
      (minimum : Rat) ≤ value ∧ value ≤ (maximum : Rat) := by
  constructor
  · intro accepted
    cases accepted with
    | real _ lower upper => exact ⟨lower _ (by simp), upper _ (by simp)⟩
  · rintro ⟨lower, upper⟩
    exact .real value (by simpa) (by simpa)

theorem exact_enum_membership {choices : List String} {value : String} :
    Accepts (.text (some choices)) (.text value) ↔ value ∈ choices := by
  constructor
  · intro accepted
    cases accepted with
    | text _ member => exact member choices (by simp)
  · exact fun member => .text value (by simpa)

theorem fixed_boolean_exact {choice value : Bool} :
    Accepts (.boolean (some choice)) (.boolean value) ↔ value = choice := by
  constructor
  · intro accepted
    cases accepted with
    | boolean _ fixed => exact fixed choice (by simp)
  · exact fun same => .boolean value (by simpa)

end OpenAIVec.SchemaTasks
