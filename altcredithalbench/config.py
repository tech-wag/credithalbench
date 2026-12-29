"""Default model line-up and prices (USD per million tokens: input, output).

CHECK BEFORE RUNNING: model names and prices change often. Prices below were taken from the
providers' pricing pages in late December 2026; Google's Gemini prices rise on January 1, 2027,
and the values here already use the higher January rates. Reasoning ("thinking") tokens are
billed as output, so reasoning models get a larger output-token estimate. Reasoning models are
run at "low" effort: the tasks are short, it keeps the study inside the $40 cap, and it is stated
in the paper's method section. Set "reasoning" to None to use each provider's default.
"""
MODELS = [
    # name             provider              model id                     (in, out)     est. output tokens
    {"name": "claude-sonnet-5.5", "provider": "anthropic", "model": "claude-sonnet-5-5", "price_per_mtok": (2.00, 10.00), "est_output_tokens": 150},
    {"name": "claude-haiku-4.5",  "provider": "anthropic", "model": "claude-haiku-4-5",  "price_per_mtok": (1.00, 5.00),  "est_output_tokens": 150},
    {"name": "gpt-5.5",           "provider": "openai",    "model": "gpt-5.5",           "price_per_mtok": (2.50, 15.00), "est_output_tokens": 350, "reasoning": "low"},
    {"name": "gpt-5.4-mini",      "provider": "openai",    "model": "gpt-5.4-mini",      "price_per_mtok": (0.75, 4.50),  "est_output_tokens": 350, "reasoning": "low"},
    {"name": "gemini-3.1-pro",    "provider": "google",    "model": "gemini-3.1-pro-preview", "price_per_mtok": (2.00, 12.00), "est_output_tokens": 350, "reasoning": "low"},
    {"name": "gemini-3.6-flash",  "provider": "google",    "model": "gemini-3.6-flash",  "price_per_mtok": (1.50, 7.50),  "est_output_tokens": 350, "reasoning": "low"},
    {"name": "gpt-oss-120b",      "provider": "groq",      "model": "openai/gpt-oss-120b", "price_per_mtok": (0.15, 0.75), "est_output_tokens": 350, "reasoning": "low", "workers": 1},  # open weights; Groq retired Llama 3.3 70B in Aug 2026
]
CAP_USD = 40.0
REPEATS = 3            # total runs for the repeat subset
REPEAT_FRACTION = 0.10 # about 10% of items are repeated, to measure run-to-run stability
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
