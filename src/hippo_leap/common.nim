const
  Version* = "0.1.0"
  DefaultPort* = 8080
  DefaultAddress* = "0.0.0.0"
  DefaultModel* = "stub"
  DefaultServerWorkerThreads* = 8
  DefaultMaxBodyLen* = 128 * 1024 * 1024
  DefaultMaxHeadersLen* = 64 * 1024

type
  HippoLeapError* = object of CatchableError
