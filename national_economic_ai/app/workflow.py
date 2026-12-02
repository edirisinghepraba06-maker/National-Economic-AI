"""
workflow.py - the bottom box of the reference design:
  Recommendations -> Official validation -> Human approval -> Implementation -> Monitoring

THE AI CAN ONLY CREATE RECOMMENDATIONS. People move them forward.
Each step needs a particular role, so AI can never approve its own ideas.
"""

# current status -> (next status, role required to make that move)
TRANSITIONS = {
    "recommended": ("validated", "official"),    # Official validation
    "validated":   ("approved", "approver"),     # Human approval
    "approved":    ("implemented", "official"),  # Implementation
    "implemented": ("monitoring", "official"),   # Monitoring
}


class WorkflowError(Exception):
    pass


def next_step(status: str, role: str) -> str:
    """Return the new status, or raise WorkflowError if not allowed."""
    if status not in TRANSITIONS:
        raise WorkflowError(f"'{status}' is the final stage; nothing further to do.")
    new_status, required_role = TRANSITIONS[status]
    if role != required_role:
        raise WorkflowError(f"Moving '{status}' -> '{new_status}' requires role '{required_role}', not '{role}'.")
    return new_status


# Statuses that count as "the humans said yes" - used by the "approved only" scenario.
APPROVED_STATUSES = ("approved", "implemented", "monitoring")
