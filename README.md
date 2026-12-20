# lockblame

Finds which change broke an LLM serving release.

You give it a release that passed and one that failed. It tells you which change caused the failure, even when two changes are fine alone and only fail together. If the difference is just noise, it says so and blames nothing.

## Status

Just started. I'm building this to learn, so nothing works yet.
