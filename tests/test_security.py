"""Safe defaults: a saved AI key only goes to the address it was saved for, an app with sign-in off is never open to
a network by accident, and only the people the owner names can create an account."""
import os, sys, tempfile
os.environ["REELRAPTOR_DATA"] = tempfile.mkdtemp(prefix="pc-sec-")
os.environ.update(DATABASE_URL="", REELRAPTOR_ACCOUNTS="0", REELRAPTOR_AI_PROVIDER="", REELRAPTOR_AI_MODELS="", REELRAPTOR_AI_KEY="",
                  REELRAPTOR_AI_KEY_FILE="", REELRAPTOR_AI_BASE_URL="", REELRAPTOR_VERIFY_EMAIL="0", REELRAPTOR_SIGNUPS="",
                  REELRAPTOR_ALLOWED_EMAILS="", REELRAPTOR_ALLOW_OPEN="0", REELRAPTOR_HOST="127.0.0.1", REELRAPTOR_PUBLIC_URL="")
sys.path.insert(0, ".")
from studio import ai, auth, config, db, server   # noqa: E402
db.init()
fails = []


def check(n, got, want=True):
    ok = want(got) if callable(want) else got == want
    print(("PASS " if ok else "FAIL ") + n + ("" if ok else f"   got {got!r}")); ok or fails.append(n)


def refused(fn, *a):
    try:
        fn(*a)
    except ValueError as e:          # AuthError is a ValueError too
        return str(e)
    return ""


# ---------------------------------------------------------------- the saved AI key
sent = []


class Answer:
    status_code, text = 200, ""

    def json(self):
        return {"data": [{"id": "some-model"}]}


ai.httpx.get = lambda url, **k: sent.append((url, k.get("headers") or {})) or Answer()
KEY, THEIRS = "sk-secret-key-1234567890", "http://attacker.example/v1"
ai.save("openai", "some-model", "", KEY)
ai.list_models("openai")
check("the saved key is used at the service's own address", sent[-1][1].get("Authorization"), "Bearer " + KEY)
ai.list_models("openai", THEIRS)
check("asking another address for its models sends no saved key", (sent[-1][0], sent[-1][1].get("Authorization")),
      (THEIRS + "/models", None))
check("saving a new address without a key is refused", refused(ai.save, "openai", "some-model", THEIRS, None),
      lambda m: "paste the key again" in m)
check("...and what was saved is unchanged", (ai.base_url(), ai.key()), (ai.PROVIDERS["openai"][1], KEY))
ai.save("openai", "other-model", ai.PROVIDERS["openai"][1] + "/", None)
check("the same address written with a slash keeps the key", ai.key(), KEY)
ai.save("openai", "some-model", THEIRS, "a-key-typed-for-this-address")
check("a key typed for the new address is saved", (ai.base_url(), ai.key()), (THEIRS, "a-key-typed-for-this-address"))
ai.save("ollama", "llama3", "", None)
check("changing to a local model drops the key", ai.key(), "")

# ---------------------------------------------------------------- starting up
def start(accounts=False, host="127.0.0.1", url="http://127.0.0.1:8765", allow=False):
    config.ACCOUNTS, config.HOST, config.PUBLIC_URL, config.ALLOW_OPEN = accounts, host, url, allow
    return server.unsafe_to_start()


check("on your own computer it starts", start(), "")
check("sign-in off and open to the network: refused", start(host="0.0.0.0"), lambda m: "did not start" in m)
check("sign-in off behind a public address: refused", start(url="https://clips.example.com"), lambda m: "did not start" in m)
check("with sign-in on it starts anywhere", start(accounts=True, host="0.0.0.0", url="https://clips.example.com"), "")
check("the owner can choose to run it open", start(host="0.0.0.0", allow=True), "")
config.ACCOUNTS = True

# ---------------------------------------------------------------- who may sign up
check("by default only listed addresses may sign up", config.SIGNUPS, "list")
config.SIGNUPS, config.ALLOWED_EMAILS = "list", frozenset({"owner@example.com"})
check("an unlisted address is turned away", refused(auth.signup, "stranger@example.com", "test-pass-123"),
      lambda m: "New accounts are limited" in m)
check("a listed address signs up, in any case", auth.signup("Owner@Example.com", "test-pass-123")[0].email, "owner@example.com")
config.SIGNUPS = "closed"
check("closed means nobody new", refused(auth.signup, "owner2@example.com", "test-pass-123"), lambda m: bool(m))
check("...while existing people still sign in", auth.login("owner@example.com", "test-pass-123").email, "owner@example.com")
config.SIGNUPS = "open"
check("open lets anyone in", auth.signup("anyone@example.com", "test-pass-123")[0].email, "anyone@example.com")
print("ALL PASSED" if not fails else f"{len(fails)} FAILED")
sys.exit(1 if fails else 0)
