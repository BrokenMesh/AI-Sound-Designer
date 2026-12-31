import os
import tempfile

os.environ["SOUNDDESIGNER_HOME"] = tempfile.mkdtemp(prefix="sounddesigner-test-")
