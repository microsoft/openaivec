import OpenAIVec.Integrations

namespace OpenAIVec.Similarity

open OpenAIVec.Integrations.DuckDB

/-- The two lists are the caller's relations, before SQL introduces local aliases. -/
def rank {Query Target : Type} (k : Nat) (queries : List Query) (targets : List Target)
    (score : Query → Target → Int) : List (Nat × Query × List (Target × Int)) :=
  rankQueries k queries fun query => targets.map fun target => (target, score query target)

theorem candidate_provenance {Query Target : Type} (k : Nat) (queries : List Query)
    (targets : List Target) (score : Query → Target → Int) (id : Nat) (query : Query)
    (rows : List (Target × Int)) (target : Target) (value : Int)
    (group : (id, query, rows) ∈ rank k queries targets score) (hit : (target, value) ∈ rows) :
    query ∈ queries ∧ target ∈ targets ∧ value = score query target := by
  obtain ⟨⟨q, i⟩, position, same⟩ := List.mem_map.mp group
  simp only [Prod.mk.injEq] at same
  obtain ⟨rfl, rfl, rfl⟩ := same
  have source := (List.mergeSort_perm _ _).mem_iff.mp (List.mem_of_mem_take hit)
  obtain ⟨t, present, matched⟩ := List.mem_map.mp source
  simp only [Prod.mk.injEq] at matched
  obtain ⟨rfl, rfl⟩ := matched
  exact ⟨(List.mem_zipIdx position).2.2 ▸ List.getElem_mem _, present, rfl⟩

theorem rank_cardinality {Query Target : Type} (k : Nat) (queries : List Query)
    (targets : List Target) (score : Query → Target → Int) (id : Nat) (query : Query)
    (rows : List (Target × Int)) (group : (id, query, rows) ∈ rank k queries targets score) :
    rows.length = min k targets.length := by
  obtain ⟨⟨q, i⟩, _, same⟩ := List.mem_map.mp group
  simp only [Prod.mk.injEq] at same
  rw [← same.2.2, topK_matches_limit_or_target_count, List.length_map]

/-- Unit coordinate vectors give exact cosine scores. These fixtures avoid ties. -/
private abbrev Row := String × Int × Int

private def fixture (id name : String) (k : Nat) (queries targets : List Row) : Lean.Json :=
  let groups := rank k queries targets fun q t => q.2.1 * t.2.1 + q.2.2 * t.2.2
  let expected := groups.flatMap fun (index, q, hits) =>
    hits.map fun (t, score) => Lean.Json.arr #[Lean.toJson index, Lean.toJson q.1,
      Lean.toJson t.1, Lean.toJson score]
  Lean.Json.mkObj [
    ("id", Lean.toJson id), ("target", Lean.toJson name), ("k", Lean.toJson k),
    ("queries", Lean.toJson queries), ("targets", Lean.toJson targets), ("expected", Lean.toJson expected)]

def cases : Lean.Json :=
  let query : List Row := [("query", 1, 0)]
  let target : List Row := [("correct_target", 0, 1)]
  let repeated : List Row := [("same", 1, 0), ("same", 0, 1)]
  let both : List Row := [("north", 0, 1), ("east", 1, 0)]
  Lean.Json.arr #[
    fixture "sim-shadow" "queries" 1 query target,
    fixture "sim-case" "QuErIeS" 1 query target,
    fixture "sim-qualified" "main.queries" 1 query target,
    fixture "sim-candidates" "candidates" 1 repeated both,
    fixture "sim-ordinary" "documents" 3 repeated both,
    fixture "sim-empty" "queries" 1 query []]

end OpenAIVec.Similarity
