// UI convenience checks only; FastAPI remains the authority.
export function sourceForReview(draft, ticket, history) {
  if (!draft || ticket?.id !== draft.ticket_id || !Array.isArray(history?.items)) return undefined;
  return history.items.find(row => row.ticket_id === draft.ticket_id && row.id === draft.message_id);
}
export function canApproveReview({ draft, source, text, verified, locked }) {
  return !!(draft?.review_status === 'pending' && draft.requires_human_review === true &&
    draft.automatic_response_allowed === false && source && source.id === draft.message_id &&
    source.ticket_id === draft.ticket_id && verified === true && !locked &&
    typeof text === 'string' && text.trim() && text.trim().length <= 10000);
}
