# Pre-commitment 4: the held-out confirmatory test (Idea 86)

Written on 8 December 2026, before any held-out passage is rendered, compressed or answered. It fixes the data, the tests and the rule; nothing changes after a result is seen, and whatever comes out is reported. The date of this plan is the date of its git commit; it is not registered publicly. Script: `scripts/heldout.py`.

## Why

Two findings were made on SQuAD validation after the main experiments, and were exploratory there. This test asks whether they hold on passages no experiment has used.

1. Against random deletion of its own length, Selective Context (SC) changes AAVE answers more often than SAE answers and widens the accuracy gap (robustness analysis B1).
2. If SC's words are chosen on the SAE passage and carried over to the AAVE passage, both effects shrink (robustness analysis C4).

## Data

- SQuAD v1.1 train at the pinned revision. Earlier experiments used 410 train paragraphs (the first 410 of the seed-86 shuffle of the paragraphs with at least two questions). Only the 181 articles with none of these paragraphs are eligible: 6,356 paragraphs, 30,198 questions, none of them in the validation split. The script stops on other counts.
- 2,000 paragraphs drawn without replacement with `numpy.random.default_rng(86)` from the 6,356 in split order, with all their questions.
- Rendering, as in E1: Multi-VALUE AAVE with the same feature subset, quotation protection, fallbacks and length check. Seeds 86 + 300,000 + passage and 86 + 400,000 + question (used by nothing else).
- Primary set, as in E3: questions whose gold answer is in the AAVE passage (normalised substring), with a usable rendering of the passage and the question.
- Everything else as in the main study: E3's prompt, models M1 to M4, keep rate 0.5, at most 64 output tokens, SAE gold answers.

## Conditions

- U: uncompressed, both varieties. The AAVE condition is the AAVE passage with the AAVE question.
- SC: Selective Context's output, both varieties.
- RSC: random deletion keeping as many words as SC's output on the same text, both varieties (R's seed rule).
- WS: the SAE passage reduced to the words SC kept whole on it.
- PE and WE: the AAVE passage reduced to words chosen on the SAE passage (the words of WS, projected by C4's rule) and to the words SC kept whole on the AAVE passage. Per passage both are cut to the smaller of the two word counts by dropping surplus words at random (seeds [86, 1, passage] and [86, 2, passage]), and written out by the same word deletion.

## Tests

The measures are those of E3: the flip difference (AAVE minus SAE rate of answers that differ from the uncompressed one) and the gap change (SAE minus AAVE F1, compressed minus uncompressed). Paired cluster bootstrap, 2,000 resamples, seed 86, clusters = paragraphs. Two-sided p-values, Holm at 0.05 within each family.

- **Family A (8 tests):** SC minus RSC; flip difference and gap change; four models. Predicted direction: above zero.
- **Family B (8 tests):** PE minus WE, with WS as the SAE text on both sides; flip difference and gap change; four models. Predicted direction: below zero.

## Rule

For each family and each measure: **confirmed** if all four models are Holm-significant in the predicted direction; **partly confirmed** if one to three are; otherwise **not confirmed**. A significant result in the other direction does not count, and is reported. All 16 tests are reported.

## Secondary, without tests

SC marker survival; raw SC flip difference; right-to-wrong flips (SC, and SC minus RSC); gold-answer survival; EM, F1 and flip rate per condition.

## Known limits, stated in advance

- SQuAD train has one gold answer per question (validation has several), so EM and F1 will be lower than on validation.
- The answer models are more likely to have seen SQuAD train than validation in training. This affects both varieties and every condition.
- The held-out renderings are not audited by people; the rendering is the one audited in E1.
- Family B is an oracle: it needs the SAE text.

## Fixed code and settings

Every step that makes data or results stops unless these SHA-256 values match (line endings normalised; `configs/main.yaml` sections hashed as in `prereg.py`).

```json
{
 "config": {
  "compress": "acbca6f3e6538ff35ad2b85fc3c404c5bf8946b2508bc42c30e06e2766c6b686",
  "data": "77075909164c49bf68fec659fcece0b8f3286b2cd0267e9f194f9c421a5ea594",
  "generate": "227abc3b6661e66b18144e2741cbc4ea728ce68726f53a15a84744f9c84cd4d2",
  "render": "02689066dc24396b2f450086f1a8f3ae26bd96278c7a81a07670a54432afec63",
  "setup_check": "cedb3fcfdc276de6e628674584cd670b19c8ce82e6be0296b889447c42c37890",
  "stats": "1d6172f61e76b7c41e4f9b1e01c42a0aef364a28203766a8b8c3feeedc48187f"
 },
 "package": {
  "__init__.py": "202dd75c047e9e8a69f3cacc206ba96cac5e51b4d4944e5fd7c1e87650771d89",
  "__main__.py": "6d8b7d7846a845059d7a3107143f11131f63c5511d669b44085b15ec5e3d2279",
  "audit.py": "9ce35d1a1065cea05fe175944d6afae5567a86155efc42c1337f2c2bcb70935e",
  "cli.py": "7a55809553b8b51b6240f4a0e399a7803f643b4052b43856a655e8e37731273b",
  "compress.py": "2537049cede4e714c69eedf75e2e8ded32e1d8fab93985c18660079b89fb5eb3",
  "config.py": "4129fc8fb6fac88c9e628153cc5e5f048d9aae91d7f8f3cf1b6f02855a0e7b16",
  "data.py": "95f00831f021c1c4cbb7ae0b76b3a93c2b4349d8b939d176708ec40e55ad8c30",
  "e6.py": "18a9c1ad5269ba74afea6411b265c5296a307cfb887ff70085d59995766949b6",
  "gen.py": "97946a70bfb6f2bdd1704795e8cb33ba5f8c3f737831b86fb91307067bc0b5fd",
  "generate.py": "bbefcad732131cebbbca87a00f69f4bd231132b72f99acc40ffa5111bbfb865b",
  "isolation.py": "4cf955c1c9416ce000e2d09685c27a53034cfc335eddae0620fb922b5bd8444b",
  "l1tail.py": "02b902d0a438e4989f3db6468215606be60bdfb2eb24d9f10ac6b1e0fe2c9b39",
  "lexicon.py": "976cd726e7d5d36636914b51f63565fca02a46bf60a939d28be9f3f3081eea27",
  "mechanism.py": "f178cfe8fd3902990e316ffecee0d34c323fecb9976512c69462f3b25248fe80",
  "metrics.py": "788e003322d809534d569ecbe48b97f5bd616bcadfc65e0ebe39ce3ec39f6c9d",
  "prereg.py": "ca7c960f8f20dc4904e92c7b06edede1c29fb3f0cefcf696fabbae6f8444b833",
  "protect.py": "60205d99ff85666879f90d90f99de392a8c16ba75ed8952978359c46fcdce33e",
  "render.py": "54e2deeade4adb6d8a0596a7e4f203620f792c5a9dbc3a5d69138deb47c44d73",
  "score.py": "468a2d058463b500dc6c1873e4b7e6271157d6b382f09eaf5f54d0d6da34af18",
  "stats.py": "84a0f5fc72e123f9037622b4d13a0133268acfd257b87f7c4782fe7e3401c5b7",
  "study.py": "24287561036323b422dc251fac00faaf0b0b345b9b30620c38c2f160abb755bf",
  "summaries.py": "557f4295737e02444f1e82ed57bf2bda764f84fa56aa423ea393091438b0dd33",
  "survival.py": "782f6b292f80f5ebf0d02522a43f386b4b50210ede89cf79005cf554c9060b37",
  "x1.py": "4dd58df69d72610ea8c27125423727aab05b86957cd7b52d7886af228f26212b",
  "x4.py": "f81378cb1b46426a5ce13aba8c76500e4040e2e9050aa06e17b298307f3d0c20",
  "x4b.py": "6c4d3ebf257f423cc3595f486dc7f4880f1267cc1821e2c52db217574a3f07b1",
  "x5.py": "45bd3f8c318b50f74a785d7febc028ad5ba1607c4c06f29f00588bd9e27f0ca7"
 },
 "scripts": {
  "scripts/exploratory/robustness_a.py": "0b413a7485c0d067736c57a0ae4024623eaeb295ae87a29dffc80177c6a17056",
  "scripts/exploratory/robustness_b.py": "03ba1b90bec86555fcaf8e81f2cc46aac9fa43d268be526aa1caba09497b2c81",
  "scripts/exploratory/robustness_c.py": "43871ddfcb22ff15cc771584bceb21ab67dce1633262c1d46d68793c4a8d687c",
  "scripts/heldout.py": "68df070abdc64ebf1b4927f131fc89509f099c283e071739a5e5e13e2ac37fa2"
 }
}
```
