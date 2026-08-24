# Explicit Analysis Examples

These files are regression fixtures and command examples. They are not defaults and are never
discovered automatically by the runtime. A caller must select a source lock, target, profile lock,
and one or more objective locks for every new session.

The `load-gpu-float` target keeps the historical `phi::LoadKernel` scenario available for regression
coverage. It does not constrain the target model or the objective evaluator; another target may be
used with an objective whose applicability matches it.

Example session creation:

```bash
plugins/paddle-phi-analyzer/scripts/phi-tool session-create \
  --source-lock configs/paddle-source.lock.json \
  --target examples/targets/load-gpu-float.json \
  --profile-lock configs/header-profile.lock.json \
  --objective-lock examples/objectives/boundary-safety-v1.json \
  --project-root .
```

Multiple `--objective-lock` arguments bind multiple objectives to the same immutable session.
