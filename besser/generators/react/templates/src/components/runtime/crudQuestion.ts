/**
 * What a create/update/delete button asks before it acts; "" for nothing.
 * The model's own question, for a delete with the record it is about. A delete
 * without one asks what the bin icon of the table asks (`removeQuestion`).
 */
export function crudQuestion(confirmMessage: string | undefined, record: string, removeQuestion: string): string {
  if (!confirmMessage) return removeQuestion;
  const about = removeQuestion && record ? `\n\n${record.charAt(0).toUpperCase()}${record.slice(1)}` : "";
  return confirmMessage + about;
}
