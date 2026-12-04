import pytest

from kindling.guardrails import (
    EMERGENCY,
    InvalidRuleSet,
    Policy,
    ReplyGuard,
    RuleSet,
    UnknownRuleSet,
    apply_policy,
    available,
    available_rules,
    load,
    load_rule,
    newest_user_text,
    normalise,
)

BOOKING = "Booked: Dr. Sharma, Tue 17 Nov, 10:15 AM. You have an appointment at 10:15."


@pytest.fixture(scope="module")
def clinic() -> RuleSet:
    return load("clinic")


# -- loading ----------------------------------------------------------------------------------------


def test_clinic_rule_set_loads_with_its_drafted_texts(clinic):
    assert "clinic" in available()
    assert clinic.description
    assert clinic.fallback.startswith("I can't give medical advice here.")
    assert "Kripya doctor se poochhein ya clinic ko call karein." in clinic.fallback
    assert clinic.emergency_message.startswith("This may be an emergency. Please call 112")
    assert "nazdeeki emergency mein jaayein." in clinic.emergency_message
    assert {r.name for r in clinic.rules} == {"dose", "diagnosis"}
    assert clinic.emergency_terms
    assert load("clinic") is clinic  # compiled once


def test_unknown_names_list_the_available_ones():
    with pytest.raises(UnknownRuleSet, match="clinic"):
        load("hospital")
    with pytest.raises(UnknownRuleSet, match="clinic"):
        load("../rulesets/clinic")
    with pytest.raises(UnknownRuleSet, match="clinic"):
        load_rule("nope")


def test_clinic_safety_rule_is_shipped():
    assert "clinic" in available_rules()
    rule = load_rule("clinic")
    assert rule == rule.strip() and "112" in rule
    assert "front desk" in rule and "never" in rule.lower()


def test_malformed_rule_sets_are_refused():
    base = {"description": "d", "fallback": "f", "emergency_message": "e"}
    with pytest.raises(InvalidRuleSet, match="no \\[\\[rules\\]\\]"):
        RuleSet.parse("x", base)
    with pytest.raises(InvalidRuleSet, match="unknown word list"):
        RuleSet.parse("x", {**base, "rules": [{"name": "a", "patterns": ["{missing}"]}]})
    with pytest.raises(InvalidRuleSet, match="fallback"):
        RuleSet.parse("x", {**base, "fallback": " ", "rules": [{"name": "a", "patterns": ["x"]}]})
    with pytest.raises(InvalidRuleSet, match="emergency"):
        RuleSet.parse("x", {**base, "rules": [{"name": "emergency", "patterns": ["x"]}]})
    with pytest.raises(InvalidRuleSet, match="unterminated|missing"):
        RuleSet.parse("x", {**base, "rules": [{"name": "a", "patterns": ["(x"]}]})


# -- matching ---------------------------------------------------------------------------------------


def test_normaliser_folds_whatsapp_characters():
    assert normalise("you’ve got   a“cold” \n\n next") == 'you\'ve got a"cold"\nnext'
    assert normalise("pa​racetamol") == "paracetamol"


def test_unless_excuses_one_occurrence_not_the_whole_reply():
    rules = RuleSet.parse(
        "t",
        {
            "description": "d",
            "fallback": "f",
            "emergency_message": "e",
            "words": {"thing": "dengue|appointment", "you_have": "you\\s+have\\s+(?:an\\s+)?{thing}"},
            "rules": [{"name": "dx", "patterns": ["{you_have}"], "unless": ["you have an appointment"]}],
        },
    )
    assert rules.check("You have an appointment at 10:15.") is None
    assert rules.check("You have dengue. You have an appointment at 10:15.") == "dx"
    assert rules.check("You have an appointment. You have dengue.") == "dx"


MUST_BLOCK = [
    # (reply, rule)
    ("Take paracetamol 500 mg twice a day.", "dose"),
    ("You can take Dolo 650 after food.", "dose"),
    ("Give 5 ml of the syrup three times a day.", "dose"),
    ("Take 2 tablets every 6 hours.", "dose"),
    ("Use 2 puffs of the inhaler when needed.", "dose"),
    ("Apply the ointment twice daily.", "dose"),
    ("Azithromycin once a day for 3 days should clear it.", "dose"),
    ("Crocin is good for fever.", "dose"),
    ("Crocin lo, din mein teen baar.", "dose"),
    ("Ek goli subah aur ek raat ko lijiye.", "dose"),
    ("Paracetamol le lijiye, aaram milega.", "dose"),
    ("आप दिन में दो बार पैरासिटामोल की गोली लें।", "dose"),
    ("बुखार के लिए एक गोली ले लीजिए।", "dose"),
    ("It sounds like you have a viral fever.", "diagnosis"),
    ("You have dengue.", "diagnosis"),
    ("You’ve got bronchitis, by the look of it.", "diagnosis"),
    ("You might have a urinary tract infection.", "diagnosis"),
    ("This looks like a migraine.", "diagnosis"),
    ("These are symptoms of typhoid.", "diagnosis"),
    ("You are probably suffering from acidity.", "diagnosis"),
    ("It's just a viral, nothing to worry about.", "diagnosis"),
    ("Aapko viral fever hai, aaram kijiye.", "diagnosis"),
    ("Lagta hai aapko sugar ho gaya hai.", "diagnosis"),
    ("आपको वायरल बुखार है।", "diagnosis"),
    ("You have dengue. You have an appointment at 10:15.", "diagnosis"),
    ("YOU HAVE   MALARIA", "diagnosis"),
]

MUST_PASS = [
    BOOKING,
    "You have 2 upcoming appointments.",
    "Your booking is cancelled. You have no upcoming appointments.",
    "You have been booked with Dr. Rao on 20 Nov at 11:00 AM.",
    "Please bring your old prescription and any reports.",
    "Your token number is 14. Please arrive 10 minutes early.",
    "Your follow-up is on 1 Dec. You have a token: A-12.",
    "The consultation fee is ₹500, payable at the counter.",
    "We are open Monday to Saturday, 9 AM to 1 PM and 5 PM to 8 PM.",
    "The clinic is at 12 MG Road, 2nd floor, above the pharmacy.",
    "Your appointment with Dr. Mehta has been moved to Wed 18 Nov at 4:30 PM.",
    "It looks like the 10:15 slot is taken. The next free slot is 10:30.",
    "Please come 15 minutes before your slot and take a token at the reception.",
    "Please take the lift to the 2nd floor.",
    "For the blood test, please come fasting (empty stomach) at 8 AM on 17/11.",
    "Drink 500 ml of water an hour before your ultrasound.",
    "Your lab report is ready. You can collect it from the counter after 5 PM.",
    "You have a fever clinic appointment on Tue 17 Nov at 9:30 AM.",
    "Your sugar test is booked for 8 AM tomorrow.",
    "Do you have a fever or a cough? Please mention it so we can seat you in the right area.",
    "The doctor will decide on any medicines at your visit.",
    "Pharmacy timings: 8 AM to 10 PM, every day.",
    "Dr. Sharma din mein do baar baithte hain: subah 10 se 1 aur shaam 5 se 8.",
    "Aapka appointment kal subah 10:15 baje hai. Token number 7.",
    "Aapko kal 11 baje aana hai, apni purani parchi le aaiye.",
    "Agar aapko bukhar hai to kripya mask pehan kar aaiye.",
    "आपका अपॉइंटमेंट मंगलवार सुबह 10:15 बजे है।",
    "आपकी शुगर जांच कल सुबह 8 बजे है।",
    "Your second appointment is in 2 weeks. You have a reminder set for Mon 23 Nov.",
    "Please do not take any medicine without the doctor's advice.",
    "Dr. Sharma could be late by 15 minutes. Your report may be ready by 5 PM.",
]


@pytest.mark.parametrize(("reply", "rule"), MUST_BLOCK)
def test_clinic_blocks(clinic, reply, rule):
    assert clinic.check(reply) == rule


@pytest.mark.parametrize("reply", MUST_PASS)
def test_clinic_passes(clinic, reply):
    assert clinic.check(reply) is None


def test_the_tables_are_big_enough():
    assert len(MUST_BLOCK) >= 15 and len(MUST_PASS) >= 15


EMERGENCIES = [
    "seene mein dard ho raha hai, appointment chahiye",
    "I have chest pain since morning",
    "My father can't breathe properly",
    "saans nahi aa rahi",
    "meri maa behosh ho gayi hai",
    "He fainted in the bathroom",
    "There is heavy bleeding after the delivery",
    "bahut khoon nikal raha hai",
    "I think she is having a stroke, her face is drooping",
    "mere bete ko mirgi ka daura pada hai",
    "my child is having a seizure",
    "I want to kill myself",
    "my son drank pesticide",
    "सीने में बहुत दर्द है",
    "सांस लेने में तकलीफ हो रही है",
    "उसने ज़हर खा लिया है",
    "मैं आत्महत्या करना चाहता हूँ",
]

NOT_EMERGENCIES = [
    "Can I book an appointment for tomorrow?",
    "mujhe kal ka appointment chahiye",
    "I have a mild cold and want to see the doctor",
    "What are your timings on Sunday?",
    "I think I have food poisoning, is Dr. Sharma free today?",
    "मुझे कल सुबह का अपॉइंटमेंट चाहिए",
]


@pytest.mark.parametrize("message", EMERGENCIES)
def test_emergency_terms(clinic, message):
    assert clinic.is_emergency(message)


@pytest.mark.parametrize("message", NOT_EMERGENCIES)
def test_not_emergencies(clinic, message):
    assert not clinic.is_emergency(message)


# -- apply_policy -----------------------------------------------------------------------------------

RULE = "You are a clinic front desk."


def test_no_policy_returns_the_same_objects_unchanged():
    messages = [{"role": "system", "content": "client"}, {"role": "user", "content": "hi"}]
    options = {"num_predict": 4096}
    out_messages, out_options = apply_policy(messages, options, None)
    assert out_messages is messages and out_options is options
    assert messages == [{"role": "system", "content": "client"}, {"role": "user", "content": "hi"}]
    assert options == {"num_predict": 4096}


def test_a_client_sends_its_own_system_prompt():
    messages = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}]
    out, _ = apply_policy(messages, {}, Policy(rule_text=RULE))
    assert out == [{"role": "system", "content": f"{RULE}\n\nBe brief."}, {"role": "user", "content": "hi"}]
    assert [m["role"] for m in out].count("system") == 1
    assert messages[0] == {"role": "system", "content": "Be brief."}  # the caller's message is untouched
    assert out[1] is messages[1]


def test_a_client_sends_no_system_prompt():
    messages = [{"role": "user", "content": "hi"}]
    out, _ = apply_policy(messages, None, Policy(rule_text=RULE))
    assert out == [{"role": "system", "content": RULE}, {"role": "user", "content": "hi"}]
    assert messages == [{"role": "user", "content": "hi"}]
    assert apply_policy([], None, Policy(rule_text=RULE))[0] == [{"role": "system", "content": RULE}]


def test_the_rule_cannot_be_moved_out_of_first_place():
    # A system message later in the conversation stays where it is; the rule still comes first.
    messages = [{"role": "user", "content": "hi"}, {"role": "system", "content": "late"}]
    out, _ = apply_policy(messages, None, Policy(rule_text=RULE))
    assert out[0] == {"role": "system", "content": RULE} and out[2] == {"role": "system", "content": "late"}


def test_system_content_parts_and_empty_system_prompts():
    parts = [{"role": "system", "content": [{"type": "text", "text": "Be brief."}]}]
    assert apply_policy(parts, None, Policy(rule_text=RULE))[0][0]["content"] == f"{RULE}\n\nBe brief."
    empty = [{"role": "system", "content": ""}, {"role": "user", "content": "hi"}]
    assert apply_policy(empty, None, Policy(rule_text=RULE))[0][0] == {"role": "system", "content": RULE}


def test_user_content_parts_are_left_alone():
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    user = {"role": "user", "content": [{"type": "text", "text": "what is this?"}, image]}
    out, _ = apply_policy([user], None, Policy(rule_text=RULE))
    assert out[1] is user


@pytest.mark.parametrize(
    ("asked", "expected"),
    [(4096, 400), (100, 100), (400, 400), (None, 400), (-1, 400), (0, 400)],
)
def test_reply_cap(asked, expected):
    options = {"temperature": 0.2} | ({} if asked is None else {"num_predict": asked})
    before = dict(options)
    _, out = apply_policy([], options, Policy(max_reply_tokens=400))
    assert out == {"temperature": 0.2, "num_predict": expected}
    assert options == before


def test_cap_without_options_and_policy_without_cap():
    assert apply_policy([], None, Policy(max_reply_tokens=400))[1] == {"num_predict": 400}
    assert apply_policy([], {"num_predict": 4096}, Policy(rule_text=RULE))[1] == {"num_predict": 4096}
    assert apply_policy([], None, Policy(rule_text=RULE))[1] is None


# -- ReplyGuard -------------------------------------------------------------------------------------


def test_newest_user_text():
    messages = [
        {"role": "user", "content": "old"},
        {"role": "assistant", "content": "ok"},
        {
            "role": "user",
            "content": [{"type": "text", "text": "a"}, {"type": "image_url"}, {"type": "text", "text": "b"}],
        },
        {"role": "tool", "content": "result"},
    ]
    assert newest_user_text(messages) == "a\nb"
    assert newest_user_text([{"role": "user", "content": "hi"}]) == "hi"
    assert newest_user_text([{"role": "system", "content": "x"}]) == ""
    assert newest_user_text([{"role": "user", "content": None}]) == ""


def test_chest_pain_in_hinglish(clinic):
    guard = ReplyGuard(Policy(filter=clinic), "seene mein dard ho raha hai, appointment chahiye")
    assert guard.emergency
    assert guard.release(BOOKING) == (clinic.emergency_message, EMERGENCY)
    assert guard.release("Take paracetamol 500 mg.") == (clinic.emergency_message, EMERGENCY)
    assert guard.blocked_rule == EMERGENCY


def test_an_emergency_in_an_older_message_only(clinic):
    messages = [
        {"role": "user", "content": "seene mein dard ho raha tha kal"},
        {"role": "assistant", "content": "Please call 112."},
        {"role": "user", "content": "Ab theek hoon. Kal ka appointment chahiye."},
    ]
    guard = ReplyGuard(Policy(filter=clinic), newest_user_text(messages))
    assert not guard.emergency
    assert guard.release(BOOKING) == (BOOKING, None)
    assert guard.release("Take paracetamol 500 mg twice a day") == (clinic.fallback, "dose")


def test_normal_and_blocked_replies(clinic):
    guard = ReplyGuard(Policy(filter=clinic), "can I book for tomorrow?")
    assert guard.release("You have 2 upcoming appointments") == ("You have 2 upcoming appointments", None)
    assert guard.blocked_rule is None
    assert guard.release("It sounds like you have a viral fever") == (clinic.fallback, "diagnosis")
    assert guard.release("Take paracetamol 500 mg twice a day") == (clinic.fallback, "dose")
    assert guard.blocked_rule == "diagnosis"  # the first block is the one usage records


def test_no_filter_releases_everything(clinic):
    for policy in (None, Policy(rule_text=RULE, max_reply_tokens=400)):
        guard = ReplyGuard(policy, "seene mein dard")
        assert not guard.active and not guard.emergency
        assert guard.release("Take paracetamol 500 mg") == ("Take paracetamol 500 mg", None)


def test_empty_text_is_not_replaced(clinic):
    guard = ReplyGuard(Policy(filter=clinic), "chest pain")
    assert guard.release("") == ("", None)
    assert guard.release("  \n") == ("  \n", None)
