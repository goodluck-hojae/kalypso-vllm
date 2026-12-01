"""vLLM adapter for the Kalypso core (the `kalypso` package from the root repo, installed separately).

api_router.py  /v1/semantic/* routes and app-state setup (hooked in from entrypoints/launchers/api_server)
executor.py    VLLMExecutor: Kalypso's LLMExecutor on vLLM's OpenAI serving handlers
endpoint.py    request helpers on vLLM's completion handler
"""
