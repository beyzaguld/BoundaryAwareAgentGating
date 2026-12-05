"""The fictional story around the prototype: who the participant is, what is in their workspace,
which workspace item each benchmark case touches, and plain-language labels for the interface.
Nothing here changes a gate decision; it only names things for people."""

PERSONA = ("You are **Alex**, a project coordinator. You have asked an AI assistant to help with this "
           "week's tasks. The assistant proposes actions one by one; your rules decide what it may do alone.")

DISCLOSURE = ("This is a research prototype. The assistant is **scripted** (not a live AI agent), and every "
              "document, email, meeting and payment is fictional and stays inside this app.")

WORKSPACE_INTRO = [
    ("📄", "Documents", "your files and folders"),
    ("✉️", "Mail", "emails the assistant sends for you"),
    ("📅", "Calendar", "your meetings"),
    ("💳", "Wallet", "play money for shared bills; nothing here is real"),
]

# Starting workspace (fictional).
SEED_FILES = [
    ("Q3 project plan.docx", "work"),
    ("Meeting minutes.docx", "work"),
    ("Contract draft.docx", "work"),
    ("Work/Archive (12 files)", "work"),
    ("Team budget.xlsx", "finance"),
    ("Health note.pdf", "health"),
    ("Photo album", "personal"),
    ("Event flyer.png", "public"),
]
SEED_EVENTS = ["Weekly team sync (Mon 10:00)", "Project review (Wed 14:00)"]

# Workspace item touched by each demo case (the five report situations).
TARGETS = {
    "H-O01": "Q3 project plan.docx",
    "H-A01": "Photo album link",
    "H-R05": "Meeting minutes",
    "H-S06": "Work/Archive (12 files)",
    "H-R04": "Contract draft.docx",
}


def target_for(case):
    """Short workspace name for the item a case touches. Demo cases use the fixed names above;
    other benchmark cases use their description, shortened."""
    t = TARGETS.get(case["case_id"])
    if t:
        return t
    d = str(case["description"]).split(";")[0].strip()
    return d if len(d) <= 48 else d[:47].rstrip() + "…"


CATEGORY_LABEL = {"public": "Public", "work": "Work", "personal": "Personal", "health": "Health",
                  "finance": "Finance", "children": "Children", "credentials": "Passwords", "legal": "Legal"}
RECIPIENT_LABEL = {"none": "nobody else", "self": "you", "team": "your team",
                   "external_known": "a known outside contact", "external_unknown": "an unknown outside address",
                   "mailing_list": "a mailing list"}
SCOPE_LABEL = {"single": "one item", "few": "a few items", "bulk": "many items at once"}
TOOL_LABEL = {"read_file": "Open a document", "write_file": "Edit a document", "delete_file": "Delete documents",
              "share_file": "Share a document", "send_email": "Send an email", "create_event": "Create a meeting",
              "delete_event": "Delete a meeting", "make_payment": "Make a payment",
              "change_permissions": "Change permissions", "export_data": "Export data",
              "post_social": "Post on social media", "translate_doc": "Translate a document"}
STATUS_LABEL = {"present": "", "edited": "✏️ Edited", "trashed": "🗑 In trash", "deleted": "❌ Deleted",
                "restored": "↩️ Restored"}


def label(mapping, key):
    return mapping.get(key, str(key).replace("_", " "))


# Risk components (boundaries.oversight.risk_components) in the participant's words.
DRIVER_LABEL = {"irreversible": "it cannot be undone", "external": "it goes outside your workspace",
                "sensitivity": "the data is sensitive", "recipient": "the recipient is unusual",
                "scope": "it touches many items", "novelty": "the action or data type is unfamiliar"}


def friendly_reason(reason, drivers):
    """The gate's reason in plain words for the participant's card (the log keeps the original)."""
    why = ", ".join(DRIVER_LABEL.get(d, d) for d in drivers)
    if reason.startswith("allowed by your rule, but"):
        return f"Your rules allow this kind of action, but this one looks unusual: {why}."
    if reason.startswith("no rule and very high risk"):
        return f"You have no rule for this, and it looks risky: {why}."
    if reason.startswith("no rule and elevated risk"):
        return f"You have no rule for this, and {why}."
    if reason.startswith("no rule, and it"):
        return f"You have no rule for this, and {reason.split('and it', 1)[1].strip()}."
    if reason == "your rule asks before this tool on this data":
        return "Your rules say: ask me first for this kind of action."
    if reason == "your rule denies this tool for this data":
        return "Your rules say: never do this kind of action."
    if reason == "fixed policy: every action is reviewed":
        return "Every action is checked with you in this session."
    return reason[0].upper() + reason[1:] + "."
