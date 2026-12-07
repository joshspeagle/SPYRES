# Writing the docs

These rules apply to every user-facing page and Python docstring. Pages under `docs/design/` record visual decisions and follow their own format.

## Readers

Write for these readers in order:

1. stellar astrophysicists and MESA users;
2. numerical modelers and pipeline builders;
3. contributors.

MESA workflows lead the examples. Python and Rust examples use standard CPU arrays so each reader can run them directly.

## Sentences

- Keep prose sentences to at most 25 words and instructions to at most 20.
- Put one idea in each sentence.
- Use active voice.
- Place a condition before its instruction: "If a strict run diverges, trace the first differing step."

## Words and symbols

- Use one term for each concept, as defined in the [glossary](reference/glossary.md).
- Cite upstream MESA names only when mapping controls, files, or line numbers.
- Use one mathematical symbol per quantity, as defined on the [notation page](reference/notation.md).

## Facts

- Give each fact one canonical home, and link to it instead of repeating it.
- Keep default values and physical constants in the [defaults reference](reference/defaults.md), not on concept pages.
- State only measured values, naming the generating script, options, and run date.
- Omit internal design numbers (decision-log numbers) from user pages and docstrings. Put implementation rationale in issues, pull requests, or source comments beside the code.

## Concept pages

- Open directly with the physical mechanism or equation, avoiding rhetorical questions or meta-signposting like "This page explains".
- Include zero runnable Python code blocks under `docs/concepts/`. Link runnable workflows under Starting with SPYRES and Guides instead.
- Add at most one plain-language admonition using MkDocs syntax:

```markdown
!!! tip "In plain words"
    Hydrostatic balance holds each stellar shell in equilibrium between gravity and outward pressure gradients.
```

## Figures

Figures, captions, and diagrams follow the [drawing rules](design/brand.md#drawing-rules) on the design page.
