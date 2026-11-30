import os

from hypothesis import settings


# FUZZ_EXAMPLES=20000 pytest ...: a longer fuzzing run than the default
settings.register_profile("codec-fuzz", max_examples=int(os.environ.get("FUZZ_EXAMPLES", 5000)), deadline=None)
settings.register_profile("codec", max_examples=200, deadline=None)
settings.load_profile("codec-fuzz" if os.environ.get("FUZZ_EXAMPLES") else "codec")
