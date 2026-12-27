# Two-pass dependent lookup

Freeze the ten cap-32 models from the replication. Every record maps a unique key to an integer 0–7. The model reads a source key in 8–127. An external router uses its predicted integer directly as the second key. Keys 0–7 are always present. A causal first pass uses a duplicate source as a final placeholder. The second pass replaces that placeholder with the prediction. A control supplies the true second key. No training or model selection.

Primary comparison at 128 records is exact chain accuracy (both predictions correct), ratio minus fixed half, averaged equally over ten seeds. Report a paired 95% t interval with nine degrees of freedom. A lower bound above zero supports transfer. Secondary measures include first hop, final answer alone, oracle second hop and both final answers correct when changing only the source value redirects to a different answer. Exclude same-answer edits only from this last metric.

Use ordinary, fixed half and the published cap-32 ratio rule with 16 local tokens preserved. Reuse ordinary at 32. Test 32, 48, 64, 80, 96 and 128 records on a fresh shared 5 × 5 grid of source and target regions with two batches of 16 per cell. Population 151000000. Run the edit control at 128 only.
