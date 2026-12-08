version     = "0.1.0"
author      = "Andrew Brower"
description = "OpenAI-compatible LLM inference server in Nim"
license     = "MIT"

srcDir = "src"

bin = @["hippo_leap"]

requires "nim >= 2.1.9"
requires "hippo >= 0.17.0"
requires "mummy >= 0.4.7"
requires "openai_leap >= 16.0.0"
requires "jsony >= 1.1.6"
requires "curly >= 1.1.1"
requires "webby >= 0.2.1"
