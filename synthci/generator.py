"""Data generator — produces synthetic training examples via teacher model.

In production, this would call the OpenAI/Anthropic/Ollama API.
For the v0.1 demo, it generates realistic mock examples with seeded determinism.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

from .config import ModelConfig

# ---------------------------------------------------------------------------
# Seed-based deterministic generation
# ---------------------------------------------------------------------------

DEMO_TASKS: dict[str, list[dict[str, str]]] = {
    "qa-bot-fine-tune": [
        {"instruction": "What is the return policy for electronics?", "response": "Electronics can be returned within 30 days of purchase with original receipt. Items must be in original packaging. Opened software and earbuds are non-returnable for hygiene reasons."},
        {"instruction": "How do I reset my password?", "response": "Go to Settings → Account → Change Password. Enter your current password, then your new password twice. You'll receive a confirmation email. If you've forgotten your current password, click 'Forgot Password' on the login screen."},
        {"instruction": "Do you ship internationally?", "response": "Yes, we ship to over 60 countries. International shipping takes 7-14 business days. Import duties and taxes are the responsibility of the recipient. Free shipping applies to orders over $75 within the US and Canada only."},
        {"instruction": "Can I change my order after placing it?", "response": "Orders can be modified within 1 hour of placement. Go to Orders → select the order → click 'Modify'. After 1 hour, orders enter processing and cannot be changed. You can cancel and reorder instead."},
        {"instruction": "What payment methods do you accept?", "response": "We accept Visa, Mastercard, American Express, PayPal, Apple Pay, Google Pay, and store gift cards. We do not accept checks, money orders, or cryptocurrency at this time."},
    ],
    "customer-support": [
        {"instruction": "Handle a refund request for a damaged item", "response": "I'm sorry to hear your item arrived damaged. I'll process a full refund immediately. Could you provide your order number and, if possible, a photo of the damage? This helps us prevent similar issues. You won't need to return the damaged item."},
        {"instruction": "Respond to a customer whose delivery is late", "response": "I apologize for the delay with your order. Let me check the tracking information now. [Check tracking] Your package is currently at the [location] distribution center and should be delivered within [timeframe]. I've added a $10 credit to your account for the inconvenience."},
        {"instruction": "Explain our subscription cancellation process", "response": "You can cancel your subscription anytime from Account → Subscriptions → Cancel. Your access continues until the end of your current billing period. We don't offer partial refunds, but you won't be charged again. Would you like me to walk you through the steps?"},
        {"instruction": "Upgrade a customer to premium support", "response": "I can see you're on our Standard plan. Premium support includes 24/7 phone access, dedicated account manager, and 4-hour response SLA. The upgrade is $49/month and takes effect immediately. Would you like me to process that upgrade?"},
        {"instruction": "Troubleshoot a login issue", "response": "Let's get you back in. First, try clearing your browser cache and cookies. If that doesn't work, try an incognito/private window. Still stuck? Try the 'Forgot Password' flow — sometimes a password reset resolves session conflicts. If none of these work, let me know and I'll escalate to our technical team."},
    ],
    "code-review": [
        {"instruction": "Review this Python function for SQL injection vulnerability", "response": "This function is vulnerable to SQL injection. The user input is directly interpolated into the query string. Use parameterized queries instead: `cursor.execute('SELECT * FROM users WHERE id = %s', (user_id,))`. Never use f-strings or string concatenation with user input in SQL queries."},
        {"instruction": "Suggest improvements for this React component", "response": "1. Extract the inline styles to a CSS module. 2. The useEffect has a missing dependency — add `userId` to the dependency array. 3. Consider using React Query or SWR instead of manual fetch + useState. 4. Add a loading and error state. 5. Memoize the filtered list with useMemo."},
        {"instruction": "Is this Python code thread-safe?", "response": "No, it's not thread-safe. The `counter` variable is shared across threads without synchronization. Use `threading.Lock` or `queue.Queue` for thread-safe communication. Better yet, use `concurrent.futures.ThreadPoolExecutor` with `as_completed` to collect results without manual locking."},
    ],
}


@dataclass
class GeneratorExample:
    instruction: str
    response: str


class DataGenerator:
    """Generates synthetic training examples using seeded deterministic sampling.

    In production mode, this calls the configured teacher model API.
    In demo mode (no API keys), it samples from built-in task templates
    with seed-based reproducibility.
    """

    def __init__(self, config: ModelConfig, seed: int = 42):
        self.config = config
        self.seed = seed
        self._rng = random.Random(seed)

    def generate(self, task: str, prompt_template: str | None, count: int) -> list[GeneratorExample]:
        """Generate `count` synthetic training examples for the given task."""
        examples: list[GeneratorExample] = []

        # Use built-in task templates if available
        templates = DEMO_TASKS.get(task, [])

        if templates:
            # Seed-based expansion with controlled variation
            for i in range(count):
                base = templates[i % len(templates)]
                variation = self._apply_variation(base, i)
                examples.append(variation)
        else:
            # Generic generation for unknown tasks
            for i in range(count):
                examples.append(GeneratorExample(
                    instruction=f"[{task}] Example {i+1}: Complete the task as specified.",
                    response=f"[{task}] Response {i+1}: Task completed successfully per specification.",
                ))

        return examples

    def _apply_variation(self, base: dict[str, str], index: int) -> GeneratorExample:
        """Apply seed-based deterministic variation to avoid exact duplicates."""
        # Use the index to deterministically vary phrasing
        variations_instruction = [
            base["instruction"],
            f"{base['instruction']} Please be specific.",
            f"Customer asks: {base['instruction']}",
            f"Help with this: {base['instruction']}",
        ]
        variations_response = [
            base["response"],
            f"Here's what you need to know: {base['response']}",
            f"Let me help with that. {base['response']}",
        ]

        inst = variations_instruction[index % len(variations_instruction)]
        resp = variations_response[index % len(variations_response)]

        return GeneratorExample(instruction=inst, response=resp)
