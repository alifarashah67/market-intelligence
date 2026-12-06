# -*- coding: utf-8 -*-
"""
orchestra_market — Market Intelligence / Crypto Lab data + analysis
pipeline. Fully isolated package: no imports from the app's existing
agent_core.py or ai_orchestra.py, no shared state. market.py (the Flask
blueprint) is the only thing that imports from here plus the app's
LLMRouter, exactly the same isolation pattern as vision.py.
"""
