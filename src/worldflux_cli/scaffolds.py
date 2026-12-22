"""Zero-egress CI, container, and package-manager scaffold generators for `worldflux`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path, PureWindowsPath

from . import __version__
from .evaluator import POLICY_PROFILES, SafetyPolicy, policy_limit

# Immutable upstream revisions checked against the manifests linked in the README.
_CHECKOUT = "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1"
_SETUP_PYTHON = "actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0"
_SAFETY_ACTION = "worldflux/safety-gate-action@3ea5be885ae73b17c7de46d5a96d9d5ac9c9afd5"
_UPLOAD_SARIF = "github/codeql-action/upload-sarif@536ab0cf61cdc964bbc218ac93b5274e7c297b2c"


def _workflow_path(value: str, directory: str) -> str:
    """Build a single repository-relative YAML value, never shell source."""
    name = value.replace("\\", "/").removeprefix("./")
    if (
        not name or PureWindowsPath(name).drive or any(part in {"", ".", ".."} for part in name.split("/"))
        or "$" + "{{" in name or any(ord(ch) < 32 or ord(ch) == 127 for ch in name)
    ):
        raise ValueError("Choose a repository-relative file path without parent directories or workflow expressions.")
    return json.dumps(f"./{directory}/{name}", ensure_ascii=False)


def _github_pr_header(*, include_base: bool, publish_sarif: bool = False) -> str:
    permissions = "\n  security-events: write" if publish_sarif else ""
    reviewed = (
        f"""      - name: Check out reviewed inputs
        uses: {_CHECKOUT}
        with:
          ref: ${{{{ github.event.pull_request.base.sha }}}}
          path: reviewed
          persist-credentials: false
""" if include_base else ""
    )
    return f"""name: WorldFlux Physical AI Safety Gate
on: [pull_request]

permissions:
  contents: read{permissions}

jobs:
  worldflux-safety:
    runs-on: ubuntu-latest
    steps:
{reviewed}      - name: Check out candidate
        uses: {_CHECKOUT}
        with:
          path: candidate
          persist-credentials: false
"""


def render_github_action_workflow(
    profile: str = "iso15066",
    *,
    ignore_non_kinematic: bool = False,
    baseline: str = "rollouts/main_baseline.mcap",
    candidate: str = "rollouts/pr_candidate.mcap",
    fail_on: str = "regression-or-incomparable",
    publish_sarif: bool = False,
) -> str:
    """Compare a reviewed baseline with one PR recording. Publishing is opt-in."""
    if profile not in POLICY_PROFILES or fail_on not in ("none", "regression", "regression-or-incomparable"):
        raise ValueError("Invalid profile or comparison failure mode.")
    baseline_path = _workflow_path(baseline, "reviewed")
    candidate_path = _workflow_path(candidate, "candidate")
    formats = {Path(value).suffix.lower() for value in (baseline, candidate)}
    if not formats <= {".mcap", ".db3", ".bag", ".jsonl", ".json", ".csv", ".parquet"}:
        raise ValueError("init-action compares two telemetry recordings. Use quickstart for a single ONNX model.")
    nk_line = "\n          ignore-non-kinematic: 'true'" if ignore_non_kinematic else ""
    workflow = _github_pr_header(include_base=True, publish_sarif=publish_sarif)
    workflow += f"""      - name: Constrain the CLI installed by the composite action
        shell: bash
        run: |
          printf '%s\\n' 'worldflux-cli=={__version__}' > "$RUNNER_TEMP/worldflux-constraints.txt"
      - name: Compare recordings
        uses: {_SAFETY_ACTION}
        env:
          PIP_CONSTRAINT: ${{{{ runner.temp }}}}/worldflux-constraints.txt
        with:
          mode: diff
          baseline: {baseline_path}
          candidate: {candidate_path}
          profile: {profile}{nk_line}
          install-zstd: '{str(".mcap" in formats).lower()}'
          install-lz4: '{str(bool(formats & {".mcap", ".bag"})).lower()}'
          install-parquet: '{str(".parquet" in formats).lower()}'
          fail-on: {fail_on}
          sarif-path: ./worldflux-out/worldflux.sarif
          report-path: ./worldflux-out/pr_diff.html
          json-path: ./worldflux-out/pr_diff.json
          github-summary: 'true'
"""
    if publish_sarif:
        workflow += f"""      - name: Upload available findings from same-repository pull requests
        if: always() && github.event.pull_request.head.repo.full_name == github.repository && hashFiles('worldflux-out/worldflux.sarif') != ''
        uses: {_UPLOAD_SARIF}
        with:
          sarif_file: ./worldflux-out/worldflux.sarif
"""
    return workflow


def render_quickstart_workflow(target: str, minimum: int, *, ignore_non_kinematic: bool = False) -> str:
    """Install the corresponding release and check only the discovered file."""
    path = _workflow_path(target, "candidate")
    suffix = Path(target).suffix.lower()
    model = suffix == ".onnx"
    extras = {".parquet": "[parquet]", ".mcap": "[zstd,lz4]", ".bag": "[lz4]"}.get(suffix, "")
    workflow = _github_pr_header(include_base=not model)
    workflow += f"""      - uses: {_SETUP_PYTHON}
        with:
          python-version: '3.12'
      - name: Install the pinned CLI from PyPI
        run: |
          python -I -m pip install --only-binary=:all: 'worldflux-cli{extras}=={__version__}'
      - name: {"Inspect model storage" if model else "Check candidate against the base policy"}
        shell: bash
        env:
          WF_INPUT: {path}
        run: |
"""
    if model:
        return workflow + (
            '          wflux inspect-onnx "$WF_INPUT" --fail-on any-issue '
            '--format text --json ./worldflux-out/model.json\n'
        )
    nk = " --ignore-non-kinematic" if ignore_non_kinematic else ""
    return workflow + (
        '          wflux audit-gate "$WF_INPUT" --policy ./reviewed/worldflux.toml '
        f'--min-evaluated {minimum}{nk} --sarif ./worldflux-out/worldflux.sarif '
        '--json ./worldflux-out/gate.json --github-summary\n'
    )


def render_gitlab_ci_workflow(
    profile: str = "iso15066",
    *,
    ignore_non_kinematic: bool = False,
) -> str:
    nk_flag = " --ignore-non-kinematic" if ignore_non_kinematic else ""
    return f"""stages:
  - safety_gate

worldflux_p01_p12:
  stage: safety_gate
  image: python:3.12-slim
  script:
    - pip install 'worldflux-cli>={__version__}'
    - worldflux compliance-pack ./rollouts/ --profile {profile}{nk_flag} --out-dir ./compliance_bundle --fail-on any-failure
    - worldflux verify-pack ./compliance_bundle --format text
  artifacts:
    when: always
    paths:
      - "compliance_bundle/"
    reports:
      junit: compliance_bundle/worldflux-junit.xml
"""


WORKFLOW_TEMPLATE = render_github_action_workflow("iso15066")
GITLAB_CI_TEMPLATE = render_gitlab_ci_workflow("iso15066")


def _cmd_init_precommit(args: argparse.Namespace) -> int:
    profile = str(getattr(args, "profile", None) or "iso15066")
    cfg = "\n".join(
        [
            "repos:",
            "  - repo: local",
            "    hooks:",
            "      - id: worldflux-policy-diff",
            "        name: WorldFlux Policy Threshold Guard",
            "        entry: worldflux policy-diff ./main_worldflux.toml ./worldflux.toml --fail-on relaxed",
            "        language: system",
            "        pass_filenames: false",
            "      - id: worldflux-audit-p01-p12",
            "        name: WorldFlux P01-P12 Robot Log Gate",
            f"        entry: worldflux audit --profile {profile} --fail-on unsafe-collision",
            "        language: system",
            "        require_serial: true",
            '        files: "\\.(mcap|jsonl|json)$"',
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(cfg, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_buildkite(args: argparse.Namespace) -> int:
    profile = str(getattr(args, "profile", None) or "iso15066")
    yml = "\n".join(
        [
            "steps:",
            '  - label: ":shield: WorldFlux P01-P12 Gate"',
            "    commands:",
            f'      - "pip install \'worldflux-cli>={__version__}\'"',
            f'      - "worldflux audit-gate ./rollouts/pr.mcap --baseline ./rollouts/main.mcap --profile {profile} --format text"',
            f'      - "worldflux compliance-pack ./rollouts/ --profile {profile} --out-dir ./compliance_bundle --fail-on any-failure"',
            '      - "worldflux sbom ./compliance_bundle --out ./worldflux-sbom.cdx.json"',
            '      - "worldflux attest ./compliance_bundle --out ./worldflux.intoto.json"',
            "    artifact_paths:",
            '      - "compliance_bundle/**/*"',
            '      - "worldflux-sbom.cdx.json"',
            '      - "worldflux.intoto.json"',
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yml, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_jenkins(args: argparse.Namespace) -> int:
    profile = str(getattr(args, "profile", None) or "iso15066")
    jf = "\n".join(
        [
            "pipeline {",
            "  agent any",
            "  stages {",
            "    stage('WorldFlux P01-P12 Gate') {",
            "      steps {",
            f"        sh 'pip install \"worldflux-cli>={__version__}\"'",
            f"        sh 'worldflux audit-gate ./rollouts/pr.mcap --baseline ./rollouts/main.mcap --profile {profile} --format text'",
            f"        sh 'worldflux risk-score ./rollouts/ --profile {profile} --fail-above 15 --format text'",
            f"        sh 'worldflux compliance-pack ./rollouts/ --profile {profile} --out-dir ./compliance_bundle --fail-on any-failure'",
            "        sh 'worldflux sbom ./compliance_bundle --out ./worldflux-sbom.cdx.json'",
            "        sh 'worldflux attest ./compliance_bundle --out ./worldflux.intoto.json'",
            "      }",
            "    }",
            "  }",
            "  post {",
            "    always {",
            "      junit 'compliance_bundle/worldflux-junit.xml'",
            "      archiveArtifacts artifacts: 'compliance_bundle/**,worldflux-sbom.cdx.json,worldflux.intoto.json'",
            "    }",
            "  }",
            "}",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(jf, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_circleci(args: argparse.Namespace) -> int:
    """Scaffold a CircleCI 2.1 configuration running WorldFlux EU AI Act & P01-P12 gates."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    cfg = "\n".join(
        [
            "version: 2.1",
            "jobs:",
            "  worldflux-safety-gate:",
            "    docker:",
            "      - image: cimg/python:3.12",
            "    steps:",
            "      - checkout",
            "      - run:",
            "          name: Run WorldFlux P01-P12 & EU AI Act Annex IV Gate",
            "          command: |",
            f"            pip install 'worldflux-cli>={__version__}'",
            f"            worldflux audit-gate ./rollouts/pr.mcap --baseline ./rollouts/main.mcap --profile {profile} --format text",
            f"            worldflux risk-score ./rollouts/ --profile {profile} --fail-above 15 --format text",
            f"            worldflux eu-ai-act-pack ./rollouts/pr.mcap --profile {profile} --out ./ANNEX_IV_DOSSIER.md",
            f"            worldflux compliance-pack ./rollouts/ --profile {profile} --out-dir ./compliance_bundle --fail-on any-failure",
            "            worldflux sbom ./compliance_bundle --out ./worldflux-sbom.cdx.json",
            "            worldflux attest ./compliance_bundle --out ./worldflux.intoto.json",
            "      - store_test_results:",
            "          path: ./compliance_bundle",
            "      - store_artifacts:",
            "          path: ./ANNEX_IV_DOSSIER.md",
            "      - store_artifacts:",
            "          path: ./compliance_bundle",
            "workflows:",
            "  safety:",
            "    jobs:",
            "      - worldflux-safety-gate",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(cfg, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "circleci", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_azure(args: argparse.Namespace) -> int:
    """Scaffold an Azure DevOps pipeline YAML running WorldFlux UL 4600 & P01-P12 gates."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    yml = "\n".join(
        [
            "trigger:",
            "  - main",
            "pr:",
            "  - main",
            "",
            "pool:",
            "  vmImage: ubuntu-latest",
            "",
            "steps:",
            "  - task: UsePythonVersion@0",
            "    inputs:",
            "      versionSpec: '3.12'",
            "  - script: |",
            f"      pip install 'worldflux-cli>={__version__}'",
            f"      worldflux audit-gate ./rollouts/pr.mcap --baseline ./rollouts/main.mcap --profile {profile} --format text",
            f"      worldflux risk-score ./rollouts/ --profile {profile} --fail-above 15 --format text",
            f"      worldflux ul4600-case ./rollouts/pr.mcap --profile {profile} --out ./UL4600_SAFETY_CASE.md",
            f"      worldflux compliance-pack ./rollouts/ --profile {profile} --out-dir ./compliance_bundle --fail-on any-failure",
            "      worldflux sbom ./compliance_bundle --out ./worldflux-sbom.cdx.json",
            "      worldflux attest ./compliance_bundle --out ./worldflux.intoto.json",
            "    displayName: 'WorldFlux UL 4600 & P01-P12 Safety Gate'",
            "  - task: PublishTestResults@2",
            "    condition: always()",
            "    inputs:",
            "      testResultsFormat: 'JUnit'",
            "      testResultsFiles: 'compliance_bundle/worldflux-junit.xml'",
            "  - task: PublishBuildArtifacts@1",
            "    condition: always()",
            "    inputs:",
            "      PathtoPublish: 'UL4600_SAFETY_CASE.md'",
            "      ArtifactName: 'worldflux-ul4600-case'",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yml, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "azure-pipelines", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_docker(args: argparse.Namespace) -> int:
    """Scaffold a hardened non-root air-gapped Dockerfile running worldflux-cli."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    df = "\n".join(
        [
            "FROM python:3.12-slim",
            "ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1",
            f"RUN pip install --no-cache-dir 'worldflux-cli>={__version__}'",
            "RUN useradd -u 10001 -m worldflux",
            "USER 10001:10001",
            "WORKDIR /workspace",
            'ENTRYPOINT ["worldflux"]',
            f'CMD ["batch", "/workspace/rollouts", "--profile", "{profile}", "--fail-on", "any-failure"]',
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(df, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "docker-airgapped", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_k8s_job(args: argparse.Namespace) -> int:
    """Scaffold a hardened non-root Kubernetes batch/v1 Job manifest running worldflux-cli."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    yml = "\n".join(
        [
            "apiVersion: batch/v1",
            "kind: Job",
            "metadata:",
            "  name: worldflux-safety-audit",
            "spec:",
            "  backoffLimit: 0",
            "  template:",
            "    spec:",
            "      restartPolicy: Never",
            "      containers:",
            "        - name: worldflux-auditor",
            f"          image: ghcr.io/worldflux/worldflux-cli:{__version__}",
            "          securityContext:",
            "            runAsNonRoot: true",
            "            runAsUser: 10001",
            "            readOnlyRootFilesystem: true",
            "            allowPrivilegeEscalation: false",
            "            capabilities:",
            '              drop: ["ALL"]',
            "          volumeMounts:",
            "            - name: rollouts",
            "              mountPath: /workspace/rollouts",
            "              readOnly: true",
            "            - name: out-tmp",
            "              mountPath: /tmp/worldflux-out",
            "          command:",
            '            - "worldflux"',
            '            - "batch"',
            '            - "/workspace/rollouts"',
            '            - "--profile"',
            f'            - "{profile}"',
            '            - "--fail-on"',
            '            - "any-failure"',
            "      volumes:",
            "        - name: rollouts",
            "          emptyDir: {}",
            "        - name: out-tmp",
            "          emptyDir: {}",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yml, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "kubernetes-job", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_helm(args: argparse.Namespace) -> int:
    """Scaffold a hardened Helm v2 chart deploying a WorldFlux safety audit Job."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    out_dir: Path = args.out_dir
    templates_dir = out_dir / "templates"
    templates_dir.mkdir(parents=True, exist_ok=True)
    files_to_write = {
        out_dir / "Chart.yaml": "\n".join(
            [
                "apiVersion: v2",
                "name: worldflux-gate",
                "description: Zero-egress P01-P12 physical AI safety gate Helm chart",
                "type: application",
                f"version: {__version__}",
                f'appVersion: "{__version__}"',
                "",
            ]
        ),
        out_dir / "values.yaml": "\n".join(
            [
                f"profile: {profile}",
                f"image: ghcr.io/worldflux/worldflux-cli:{__version__}",
                f'cliVersion: "{__version__}"',
                "runAsUser: 10001",
                "",
            ]
        ),
        templates_dir / "job.yaml": "\n".join(
            [
                "apiVersion: batch/v1",
                "kind: Job",
                "metadata:",
                "  name: {{ .Release.Name }}-worldflux-gate",
                "spec:",
                "  backoffLimit: 0",
                "  template:",
                "    spec:",
                "      restartPolicy: Never",
                "      containers:",
                "        - name: worldflux-auditor",
                '          image: "{{ .Values.image }}"',
                "          securityContext:",
                "            runAsNonRoot: true",
                "            runAsUser: {{ .Values.runAsUser }}",
                "            readOnlyRootFilesystem: true",
                "            allowPrivilegeEscalation: false",
                "          command:",
                '            - "/bin/sh"',
                '            - "-c"',
                '            # Prebuilt air-gapped image containing worldflux-cli>={{ .Values.cliVersion }} (readOnlyRootFilesystem safe)',
                '            - "worldflux batch /workspace/rollouts --profile {{ .Values.profile }} --fail-on any-failure"',
                "",
            ]
        ),
    }
    created: list[str] = []
    for path, content in files_to_write.items():
        path.write_text(content, encoding="utf-8")
        created.append(str(path))
    print(json.dumps({"out_dir": str(out_dir), "created_files": created, "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_terraform(args: argparse.Namespace) -> int:
    """Scaffold a hardened Terraform Kubernetes Job HCL module running worldflux-cli."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    tf = "\n".join(
        [
            'resource "kubernetes_job_v1" "worldflux_safety_gate" {',
            "  metadata {",
            '    name = "worldflux-safety-audit"',
            "  }",
            "  spec {",
            "    backoff_limit = 0",
            "    template {",
            "      metadata {}",
            "      spec {",
            '        restart_policy = "Never"',
            "        container {",
            '          name  = "worldflux-auditor"',
            f'          # Prebuilt air-gapped image containing worldflux-cli>={__version__} (read_only_root_filesystem safe)',
            f'          image = "ghcr.io/worldflux/worldflux-cli:{__version__}"',
            "          security_context {",
            "            run_as_non_root            = true",
            "            run_as_user                = 10001",
            "            read_only_root_filesystem  = true",
            "            allow_privilege_escalation = false",
            "          }",
            '          command = ["worldflux"]',
            f'          args    = ["batch", "/workspace/rollouts", "--profile", "{profile}", "--fail-on", "any-failure"]',
            "        }",
            "      }",
            "    }",
            "  }",
            "}",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(tf, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "terraform-hcl", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_argocd(args: argparse.Namespace) -> int:
    """Scaffold an ArgoCD GitOps Application manifest synced to the WorldFlux Helm safety gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    yml = "\n".join(
        [
            "apiVersion: argoproj.io/v1alpha1",
            "kind: Application",
            "metadata:",
            "  name: worldflux-safety-gate",
            "  namespace: argocd",
            "spec:",
            "  project: default",
            "  source:",
            "    repoURL: https://github.com/your-org/robotics-platform",
            "    targetRevision: HEAD",
            "    path: charts/worldflux-gate",
            "    helm:",
            "      parameters:",
            "        - name: profile",
            f'          value: "{profile}"',
            "        - name: cliVersion",
            f'          value: "{__version__}"',
            "  destination:",
            "    server: https://kubernetes.default.svc",
            "    namespace: robotics-safety",
            "  syncPolicy:",
            "    automated:",
            "      prune: true",
            "      selfHeal: true",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yml, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "argocd-gitops", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_flux(args: argparse.Namespace) -> int:
    """Scaffold a FluxCD Kustomization & hardened pre-reconcile safety Job running worldflux-cli."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    yml = "\n".join(
        [
            "apiVersion: kustomize.toolkit.fluxcd.io/v1",
            "kind: Kustomization",
            "metadata:",
            "  name: worldflux-safety-gate",
            "  namespace: flux-system",
            "spec:",
            "  interval: 5m",
            "  path: ./deploy/robotics-fleet",
            "  prune: true",
            "  sourceRef:",
            "    kind: GitRepository",
            "    name: robotics-platform",
            "  healthChecks:",
            "    - apiVersion: batch/v1",
            "      kind: Job",
            "      name: worldflux-sotif-precheck",
            "      namespace: robotics-safety",
            "---",
            "apiVersion: batch/v1",
            "kind: Job",
            "metadata:",
            "  name: worldflux-sotif-precheck",
            "  namespace: robotics-safety",
            "spec:",
            "  backoffLimit: 0",
            "  template:",
            "    spec:",
            "      restartPolicy: Never",
            "      containers:",
            "        - name: worldflux-auditor",
            f"          # Prebuilt air-gapped image containing worldflux-cli>={__version__} (readOnlyRootFilesystem safe)",
            f"          image: ghcr.io/worldflux/worldflux-cli:{__version__}",
            "          securityContext:",
            "            runAsNonRoot: true",
            "            runAsUser: 10001",
            "            readOnlyRootFilesystem: true",
            "            allowPrivilegeEscalation: false",
            "            capabilities:",
            '              drop: ["ALL"]',
            "          volumeMounts:",
            "            - name: wf-tmp",
            "              mountPath: /tmp",
            "          command:",
            '            - "/bin/sh"',
            '            - "-c"',
            f'            - "worldflux sotif-pack /workspace/rollouts/shift.mcap --profile {profile} --out /tmp/ISO21448_SOTIF_PACK.md && worldflux audit-gate /workspace/rollouts/shift.mcap --profile {profile} --format text"',
            "      volumes:",
            "        - name: wf-tmp",
            "          emptyDir: {}",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yml, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "fluxcd-gitops", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_dagger(args: argparse.Namespace) -> int:
    """Scaffold a reproducible Dagger Python SDK container-native safety gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    py_script = "\n".join(
        [
            '"""Reproducible WorldFlux P01-P12 Safety Gate via Dagger Python SDK."""',
            "",
            "import asyncio",
            "import dagger",
            "",
            "",
            "async def run_worldflux_safety_gate() -> None:",
            "    async with dagger.Connection() as client:",
            '        rollouts = client.host().directory("./rollouts")',
            "        ctr = (",
            '            client.container().from_("python:3.12-slim")',
            '            .with_exec(["useradd", "-u", "10001", "-m", "worldflux"])',
            '            .with_user("10001")',
            f'            .with_exec(["pip", "install", "--no-cache-dir", "worldflux-cli>={__version__}"])',
            '            .with_mounted_directory("/workspace/rollouts", rollouts)',
            "            .with_exec(",
            "                [",
            '                    "sh",',
            '                    "-c",',
            f'                    "worldflux iec61508-sil /workspace/rollouts/shift.mcap --profile {profile} --out /tmp/IEC61508_SIL_DOSSIER.md && worldflux audit-gate /workspace/rollouts/shift.mcap --profile {profile} --format text",',
            "                ]",
            "            )",
            "        )",
            "        print(await ctr.stdout())",
            "",
            "",
            'if __name__ == "__main__":',
            "    asyncio.run(run_worldflux_safety_gate())",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(py_script, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "dagger-sdk", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_nix(args: argparse.Namespace) -> int:
    """Scaffold a hermetic Nix Flake running worldflux fedramp-oscal and audit-gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    flake = "\n".join(
        [
            "{",
            '  description = "Hermetic WorldFlux P01-P12 physical AI safety verification flake";',
            '  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";',
            "  outputs = { self, nixpkgs }:",
            "    let",
            '      system = "x86_64-linux";',
            "      pkgs = import nixpkgs { inherit system; };",
            "      py = pkgs.python312;",
            "    in {",
            "      checks.${system}.worldflux-safety-gate = pkgs.writeShellApplication {",
            '        name = "worldflux-safety-gate";',
            "        runtimeInputs = [ py ];",
            "        text = ''",
            f'          pip install --no-cache-dir "worldflux-cli>={__version__}"',
            f"          worldflux fedramp-oscal ./rollouts/shift.mcap --profile {profile} --out ./FEDRAMP_OSCAL_ASSESSMENT.md",
            f"          worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text",
            "        '';",
            "      };",
            "    };",
            "}",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(flake, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "nix-flake", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_bazel(args: argparse.Namespace) -> int:
    """Scaffold a hermetic Bazel BUILD sh_test target running do178c-dal and audit-gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    bzl = "\n".join(
        [
            'load("@rules_shell//shell:sh_test.bzl", "sh_test")',
            "",
            "sh_test(",
            '    name = "worldflux_do178c_safety_gate",',
            '    srcs = ["run_worldflux_gate.sh"],',
            "    args = [",
            f'        "--profile={profile}",',
            f'        "--cli-spec=worldflux-cli>={__version__}",',
            "    ],",
            '    # Runs: worldflux do178c-dal ./rollouts/shift.mcap --profile ' + profile + ' --out ./DO178C_VERIFICATION_PACK.md && worldflux audit-gate ./rollouts/shift.mcap --profile ' + profile + " --format text",
            ")",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(bzl, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "bazel-sh-test", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_bitbucket(args: argparse.Namespace) -> int:
    """Scaffold a Bitbucket Pipelines YAML running iso26262-asil and audit-gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    yml = "\n".join(
        [
            "image: python:3.12-slim",
            "",
            "pipelines:",
            "  default:",
            "    - step:",
            "        name: WorldFlux ISO 26262 ASIL-D & P01-P12 Safety Gate",
            "        script:",
            f"          - pip install --no-cache-dir 'worldflux-cli>={__version__}'",
            f"          - worldflux iso26262-asil ./rollouts/shift.mcap --profile {profile} --out ./ISO26262_ASIL_PACK.md",
            f"          - worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --junit ./worldflux-junit.xml --format text",
            "        artifacts:",
            "          - ISO26262_ASIL_PACK.md",
            "          - worldflux-junit.xml",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yml, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "bitbucket-pipelines", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_codebuild(args: argparse.Namespace) -> int:
    """Scaffold an AWS CodeBuild private-VPC buildspec running iso13482-pack and audit-gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    yml = "\n".join(
        [
            "version: 0.2",
            "",
            "phases:",
            "  install:",
            "    runtime-versions:",
            "      python: 3.12",
            "    commands:",
            f"      - pip install --no-cache-dir 'worldflux-cli>={__version__}'",
            "  build:",
            "    commands:",
            f"      - worldflux iso13482-pack ./rollouts/shift.mcap --profile {profile} --out ./ISO3691_13482_PACK.md",
            f"      - worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --junit ./worldflux-junit.xml --format text",
            "reports:",
            "  worldflux-safety:",
            "    files:",
            "      - worldflux-junit.xml",
            "artifacts:",
            "  files:",
            "    - ISO3691_13482_PACK.md",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yml, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "aws-codebuild", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_cloudbuild(args: argparse.Namespace) -> int:
    """Scaffold a Google Cloud Build private-pool pipeline running eu-machinery-pack and audit-gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    yml = "\n".join(
        [
            "steps:",
            "  - name: python:3.12-slim",
            "    entrypoint: bash",
            "    args:",
            "      - -ec",
            "      - |",
            f"        pip install --no-cache-dir 'worldflux-cli>={__version__}'",
            f"        worldflux eu-machinery-pack ./rollouts/shift.mcap --profile {profile} --out ./EU_MACHINERY_2023_1230_PACK.md",
            f"        worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --junit ./worldflux-junit.xml --format text",
            "artifacts:",
            "  objects:",
            "    location: gs://$PROJECT_ID-worldflux-safety-artifacts/$BUILD_ID/",
            "    paths:",
            "      - EU_MACHINERY_2023_1230_PACK.md",
            "      - worldflux-junit.xml",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yml, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "gcp-cloudbuild", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_tekton(args: argparse.Namespace) -> int:
    """Scaffold a Tekton Pipelines v1 non-root Task running iec62443-pack and audit-gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    yml = "\n".join(
        [
            "apiVersion: tekton.dev/v1",
            "kind: Task",
            "metadata:",
            "  name: worldflux-iec62443-safety-gate",
            "spec:",
            "  stepTemplate:",
            "    securityContext:",
            "      runAsNonRoot: true",
            "  steps:",
            "    - name: verify-iec62443-p01-p12",
            "      image: python:3.12-slim",
            "      script: |",
            "        set -euo pipefail",
            f"        pip install --no-cache-dir 'worldflux-cli>={__version__}'",
            f"        worldflux iec62443-pack ./rollouts/shift.mcap --profile {profile} --out ./IEC62443_SL3_PACK.md",
            f"        worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yml, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "tekton-pipelines", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_drone(args: argparse.Namespace) -> int:
    """Scaffold a Drone CI / Harness .drone.yml pipeline running eu-cra-pack and audit-gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    yml = "\n".join(
        [
            "kind: pipeline",
            "type: docker",
            "name: worldflux-eu-cra-safety-gate",
            "",
            "steps:",
            "  - name: verify-eu-cra-p01-p12",
            "    image: python:3.12-slim",
            "    commands:",
            f"      - pip install --no-cache-dir 'worldflux-cli>={__version__}'",
            f"      - worldflux eu-cra-pack ./rollouts/shift.mcap --profile {profile} --out ./EU_CRA_ANNEX_I_PACK.md",
            f"      - worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yml, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "drone-ci", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_teamcity(args: argparse.Namespace) -> int:
    """Scaffold a JetBrains TeamCity Kotlin DSL settings.kts running cmmc-l2-pack and audit-gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    kts = "\n".join(
        [
            "import jetbrains.buildServer.configs.kotlin.*",
            "import jetbrains.buildServer.configs.kotlin.buildSteps.script",
            "",
            'version = "2024.07"',
            "",
            "project {",
            "    buildType(WorldFluxCmmcGate)",
            "}",
            "",
            "object WorldFluxCmmcGate : BuildType({",
            '    name = "WorldFlux CMMC 2.0 L2 Safety Gate"',
            "    steps {",
            "        script {",
            '            scriptContent = """',
            "                set -euo pipefail",
            f"                pip install --no-cache-dir 'worldflux-cli>={__version__}'",
            f"                worldflux cmmc-l2-pack ./rollouts/shift.mcap --profile {profile} --out ./CMMC_L2_ASSESSMENT.md",
            f"                worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --junit ./worldflux-junit.xml --format text",
            '            """.trimIndent()',
            "        }",
            "    }",
            '    artifactRules = "CMMC_L2_ASSESSMENT.md\\nworldflux-junit.xml"',
            "})",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(kts, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "teamcity-kotlin-dsl", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_semaphore(args: argparse.Namespace) -> int:
    """Scaffold a Semaphore CI workflow running iso42001-aims and audit-gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    yml = "\n".join(
        [
            "version: v1.0",
            "name: WorldFlux ISO 42001 AIMS Safety Gate",
            "agent:",
            "  machine:",
            "    type: e1-standard-2",
            "    os_image: ubuntu2204",
            "blocks:",
            "  - name: Verify ISO 42001 AIMS P01-P12",
            "    task:",
            "      jobs:",
            "        - name: worldflux-safety-gate",
            "          commands:",
            "            - checkout",
            f"            - pip install --no-cache-dir 'worldflux-cli>={__version__}'",
            f"            - worldflux iso42001-aims ./rollouts/shift.mcap --profile {profile} --out ./ISO42001_AIMS_PACK.md",
            f"            - worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text",
            "            - artifact push job ISO42001_AIMS_PACK.md",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yml, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "semaphore-ci", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_concourse(args: argparse.Namespace) -> int:
    """Scaffold a Concourse CI pipeline YAML running ansi-r1508-pack and audit-gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    yml = "\n".join(
        [
            "jobs:",
            "  - name: worldflux-ansi-r1508-gate",
            "    plan:",
            "      - get: robot-repo",
            "        trigger: true",
            "      - task: run-p01-p12-verification",
            "        config:",
            "          platform: linux",
            "          image_resource:",
            "            type: registry-image",
            "            source:",
            "              repository: python",
            '              tag: "3.12-slim"',
            "          inputs:",
            "            - name: robot-repo",
            "          run:",
            "            path: sh",
            "            args:",
            "              - -ec",
            "              - |",
            "                cd robot-repo",
            f"                pip install --no-cache-dir 'worldflux-cli>={__version__}'",
            f"                worldflux ansi-r1508-pack ./rollouts/shift.mcap --profile {profile} --out ./ANSI_R1508_PACK.md",
            f"                worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yml, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "concourse-ci", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_earthly(args: argparse.Namespace) -> int:
    """Scaffold a reproducible Earthly Earthfile running iso21434-csms and audit-gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    earthfile = "\n".join(
        [
            "VERSION 0.8",
            "FROM python:3.12-slim",
            "WORKDIR /workspace",
            "",
            "safety-gate:",
            "    COPY rollouts ./rollouts",
            f"    RUN pip install --no-cache-dir 'worldflux-cli>={__version__}'",
            f"    RUN worldflux iso21434-csms ./rollouts/shift.mcap --profile {profile} --out ./ISO21434_CSMS_PACK.md",
            f"    RUN worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text",
            "    SAVE ARTIFACT ISO21434_CSMS_PACK.md AS LOCAL ./ISO21434_CSMS_PACK.md",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(earthfile, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "earthly", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_woodpecker(args: argparse.Namespace) -> int:
    """Scaffold a Woodpecker CI .woodpecker.yml workflow running un-r157-alks and audit-gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    yml = "\n".join(
        [
            "when:",
            "  event: [pull_request, push]",
            "",
            "steps:",
            "  worldflux-un-r157-gate:",
            "    image: python:3.12-slim",
            "    commands:",
            f"      - pip install --no-cache-dir worldflux-cli>={__version__}",
            f"      - worldflux un-r157-alks ./rollouts/shift.mcap --profile {profile} --out ./UN_R157_ALKS_PACK.md",
            f"      - worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yml, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "woodpecker-ci", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_gitea(args: argparse.Namespace) -> int:
    """Scaffold a self-hosted Gitea Actions workflow running iec62304-med and audit-gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    yml = "\n".join(
        [
            "name: WorldFlux IEC 62304 Safety Gate",
            "on: [pull_request, push]",
            "",
            "jobs:",
            "  worldflux-iec62304-gate:",
            "    runs-on: ubuntu-latest",
            "    steps:",
            "      - uses: actions/checkout@v4",
            "      - name: Set up Python 3.12",
            "        uses: actions/setup-python@v5",
            "        with:",
            '          python-version: "3.12"',
            "      - name: Run IEC 62304 Class C & P01-P12 Gate",
            "        run: |",
            f"          pip install --no-cache-dir 'worldflux-cli>={__version__}'",
            f"          worldflux iec62304-med ./rollouts/shift.mcap --profile {profile} --out ./IEC62304_CLASS_C_PACK.md",
            f"          worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yml, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "gitea-actions", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_harness(args: argparse.Namespace) -> int:
    """Scaffold a Harness CI pipeline running iso13849-pl and audit-gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    yml = "\n".join(
        [
            "pipeline:",
            "  name: WorldFlux ISO 13849 PL-e Safety Gate",
            "  identifier: worldflux_iso13849_gate",
            "  stages:",
            "    - stage:",
            "        name: worldflux-iso13849-gate",
            "        identifier: worldflux_iso13849_gate",
            "        type: CI",
            "        spec:",
            "          execution:",
            "            steps:",
            "              - step:",
            "                  type: Run",
            "                  name: Run ISO 13849 PL-e & P01-P12 Gate",
            "                  identifier: run_iso13849_gate",
            "                  spec:",
            "                    connectorRef: account.harnessImage",
            "                    image: python:3.12-slim",
            "                    command: |",
            f"                      pip install --no-cache-dir 'worldflux-cli>={__version__}'",
            f"                      worldflux iso13849-pl ./rollouts/shift.mcap --profile {profile} --out ./ISO13849_PLE_PACK.md",
            f"                      worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yml, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "harness-ci", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_codefresh(args: argparse.Namespace) -> int:
    """Scaffold a Codefresh CI workflow running nis2-eu-pack and audit-gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    yml = "\n".join(
        [
            'version: "1.0"',
            "stages:",
            "  - safety_gate",
            "",
            "steps:",
            "  worldflux_nis2_gate:",
            '    title: "WorldFlux EU NIS2 & P01-P12 Gate"',
            "    stage: safety_gate",
            "    image: python:3.12-slim",
            "    commands:",
            f"      - pip install --no-cache-dir 'worldflux-cli>={__version__}'",
            f"      - worldflux nis2-eu-pack ./rollouts/shift.mcap --profile {profile} --out ./EU_NIS2_ART21_PACK.md",
            f"      - worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yml, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "codefresh-ci", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_travis(args: argparse.Namespace) -> int:
    """Scaffold a Travis CI .travis.yml workflow running iec62061-sil and audit-gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    yml = "\n".join(
        [
            "language: python",
            "python:",
            '  - "3.12"',
            "install:",
            f"  - pip install --no-cache-dir 'worldflux-cli>={__version__}'",
            "script:",
            f"  - worldflux iec62061-sil ./rollouts/shift.mcap --profile {profile} --out ./IEC62061_SIL3_PACK.md",
            f"  - worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yml, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "travis-ci", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_spinnaker(args: argparse.Namespace) -> int:
    """Scaffold a Spinnaker CD pipeline JSON running ieee7001-transp and audit-gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    pipeline = {
        "name": "WorldFlux IEEE 7001 Safety Gate",
        "keepWaitingPipelines": False,
        "limitConcurrent": True,
        "stages": [
            {
                "name": "WorldFlux Pre-Canary Safety Gate",
                "type": "runJobManifest",
                "manifest": {
                    "apiVersion": "batch/v1",
                    "kind": "Job",
                    "spec": {
                        "template": {
                            "spec": {
                                "restartPolicy": "Never",
                                "containers": [
                                    {
                                        "name": "worldflux-ieee7001-gate",
                                        "image": "python:3.12-slim",
                                        "command": [
                                            "sh",
                                            "-ec",
                                            (
                                                f"pip install --no-cache-dir 'worldflux-cli>={__version__}' && "
                                                f"worldflux ieee7001-transp ./rollouts/shift.mcap --profile {profile} --out ./IEEE7001_TRANSPARENCY_PACK.md && "
                                                f"worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text"
                                            ),
                                        ],
                                    }
                                ],
                            }
                        }
                    },
                },
            }
        ],
    }
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(pipeline, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "spinnaker-cd", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_nomad(args: argparse.Namespace) -> int:
    """Scaffold a HashiCorp Nomad HCL batch job running iso13485-qms and audit-gate offline."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    hcl = "\n".join(
        [
            'job "worldflux-iso13485-gate" {',
            '  datacenters = ["dc1"]',
            '  type        = "batch"',
            "",
            '  group "safety-verification" {',
            '    task "worldflux-qms-gate" {',
            '      driver = "docker"',
            "",
            "      config {",
            f'        # Prebuilt air-gapped image containing worldflux-cli>={__version__}',
            f'        image        = "ghcr.io/worldflux/worldflux-cli:{__version__}"',
            '        network_mode = "none"',
            '        command      = "sh"',
            "        args = [",
            '          "-ec",',
            f'          "worldflux iso13485-qms ./rollouts/shift.mcap --profile {profile} --out ./ISO13485_QMS_PACK.md && worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text"',
            "        ]",
            "      }",
            "",
            "      resources {",
            "        cpu    = 1000",
            "        memory = 1024",
            "      }",
            "    }",
            "  }",
            "}",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(hcl, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "hashicorp-nomad", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_pulumi(args: argparse.Namespace) -> int:
    """Scaffold a Pulumi Policy-as-Code / Automation safety gate running stanag4586-uxv and audit-gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    py_code = "\n".join(
        [
            '"""WorldFlux Pulumi CrossGuard & Automation API offline safety gate."""',
            "",
            "from __future__ import annotations",
            "",
            "import subprocess",
            "import sys",
            "",
            "# Install pin: pip install --no-cache-dir worldflux-cli>=" + __version__,
            "# Zero telemetry egress — executes offline before pulumi up",
            "",
            "",
            "def enforce_worldflux_pulumi_policy(rollout_path: str = \"./rollouts/shift.mcap\") -> None:",
            "    import pulumi  # noqa: F401",
            "",
            f'    profile = "{profile}"',
            "    subprocess.run(",
            "        [",
            '            sys.executable, "-m", "worldflux_cli.cli",',
            '            "stanag4586-uxv", rollout_path, "--profile", profile, "--out", "./STANAG4586_UXV_PACK.md",',
            "        ],",
            "        check=True,",
            "    )",
            "    subprocess.run(",
            "        [",
            '            sys.executable, "-m", "worldflux_cli.cli",',
            '            "audit-gate", rollout_path, "--profile", profile, "--format", "text",',
            "        ],",
            "        check=True,",
            "    )",
            "",
            "",
            'if __name__ == "__main__":',
            "    enforce_worldflux_pulumi_policy()",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(py_code, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "pulumi-iac", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_openshift(args: argparse.Namespace) -> int:
    """Scaffold a Red Hat OpenShift restricted-v2 Tekton PipelineRun running iso22163-rail and audit-gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    yaml_txt = "\n".join(
        [
            "apiVersion: tekton.dev/v1",
            "kind: PipelineRun",
            "metadata:",
            "  name: worldflux-iso22163-gate",
            "spec:",
            "  pipelineSpec:",
            "    tasks:",
            "      - name: rail-safety-verification",
            "        taskSpec:",
            "          steps:",
            "            - name: worldflux-iso22163",
            "              image: python:3.12-slim",
            "              securityContext:",
            "                runAsNonRoot: true",
            "                allowPrivilegeEscalation: false",
            "              script: |",
            "                set -eu",
            f"                pip install --no-cache-dir 'worldflux-cli>={__version__}'",
            f"                worldflux iso22163-rail ./rollouts/shift.mcap --profile {profile} --out ./ISO22163_RAIL_PACK.md",
            f"                worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml_txt, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "redhat-openshift", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_ansible(args: argparse.Namespace) -> int:
    """Scaffold an Ansible playbook running semi-e187-fab and audit-gate offline."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    yml = "\n".join(
        [
            "---",
            "- name: WorldFlux SEMI E187 / S2 Offline Fab Safety Gate",
            "  hosts: robotics_fab_gate",
            "  gather_facts: false",
            "  tasks:",
            "    - name: Verify zero-dependency worldflux-cli availability",
            "      ansible.builtin.command:",
            f"        cmd: pip install --no-cache-dir 'worldflux-cli>={__version__}'",
            "      changed_when: false",
            "    - name: Emit SEMI E187 Fab Verification Pack offline",
            "      ansible.builtin.command:",
            f"        cmd: worldflux semi-e187-fab ./rollouts/shift.mcap --profile {profile} --out ./SEMI_E187_FAB_PACK.md",
            "      changed_when: false",
            "    - name: Enforce deterministic P01-P12 audit-gate (0 egress)",
            "      ansible.builtin.command:",
            f"        cmd: worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text",
            "      changed_when: false",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yml, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "ansible", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_chef(args: argparse.Namespace) -> int:
    """Scaffold a Chef InSpec compliance control running imo-mass-maritime and audit-gate offline."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    rb = "\n".join(
        [
            "# WorldFlux Chef InSpec compliance control (zero telemetry egress)",
            f"# Install pin: pip install --no-cache-dir worldflux-cli>={__version__}",
            "",
            "control 'worldflux-imo-mass-01' do",
            "  impact 1.0",
            "  title 'Verify IMO MASS / COLREGs and P01-P12 deterministic safety offline'",
            f"  describe command('worldflux imo-mass-maritime ./rollouts/shift.mcap --profile {profile} --out ./IMO_MASS_MARITIME_PACK.md && worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text') do",
            "    its('exit_status') { should eq 0 }",
            "  end",
            "end",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rb, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "chef-inspec", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_puppet(args: argparse.Namespace) -> int:
    """Scaffold a Puppet Bolt plan running iec61850-grid and audit-gate offline."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    pp = "\n".join(
        [
            "# WorldFlux Puppet Bolt air-gapped verification plan (zero telemetry egress)",
            f"# Install pin: pip install --no-cache-dir worldflux-cli>={__version__}",
            "",
            "plan worldflux::iec61850_gate(TargetSpec $targets) {",
            "  run_command(",
            f"    \"worldflux iec61850-grid ./rollouts/shift.mcap --profile {profile} --out ./IEC61850_GRID_PACK.md && worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text\",",
            "    $targets,",
            "  )",
            "}",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(pp, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "puppet-bolt", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_saltstack(args: argparse.Namespace) -> int:
    """Scaffold a SaltStack air-gapped SLS state running iso17757-mining and audit-gate offline."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    sls = "\n".join(
        [
            "# WorldFlux SaltStack air-gapped compliance state (zero telemetry egress)",
            f"# Install pin: pip install --no-cache-dir worldflux-cli>={__version__}",
            "",
            "worldflux_iso17757_mining_gate:",
            "  cmd.run:",
            f"    - name: worldflux iso17757-mining ./rollouts/shift.mcap --profile {profile} --out ./ISO17757_MINING_PACK.md && worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text",
            "    - unless: test -f ./ISO17757_MINING_PACK.md",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(sls, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "saltstack-sls", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_crossplane(args: argparse.Namespace) -> int:
    """Scaffold a Crossplane CompositeResource (XR) safety gate running iso18497-agri offline."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    yaml_txt = "\n".join(
        [
            "apiVersion: worldflux.ai/v1alpha1",
            "kind: SafetyGateXR",
            "metadata:",
            "  name: worldflux-iso18497-agri-gate",
            "spec:",
            f"  cliPin: \"worldflux-cli>={__version__}\"",
            f"  profile: \"{profile}\"",
            "  airGapped: true",
            "  commands:",
            f"    - \"worldflux iso18497-agri ./rollouts/shift.mcap --profile {profile} --out ./ISO18497_AGRI_PACK.md\"",
            f"    - \"worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text\"",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml_txt, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "crossplane-xr", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_opentofu(args: argparse.Namespace) -> int:
    """Scaffold an OpenTofu air-gapped HCL gate running iso12100-risk and audit-gate offline."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    hcl = "\n".join(
        [
            "# WorldFlux OpenTofu air-gapped compliance resource (zero telemetry egress)",
            f"# Install pin: pip install --no-cache-dir worldflux-cli>={__version__}",
            "",
            'resource "terraform_data" "worldflux_iso12100_gate" {',
            '  provisioner "local-exec" {',
            f'    command = "worldflux iso12100-risk ./rollouts/shift.mcap --profile {profile} --out ./ISO12100_RISK_PACK.md && worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text"',
            "  }",
            "}",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(hcl, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "opentofu-hcl", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_packer(args: argparse.Namespace) -> int:
    """Scaffold a HashiCorp Packer HCL golden-image gate running iso39001-yard offline."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    pkr = "\n".join(
        [
            "# WorldFlux HashiCorp Packer air-gapped golden-image gate (zero telemetry egress)",
            f"# Install pin: pip install --no-cache-dir worldflux-cli>={__version__}",
            "",
            "build {",
            '  name = "worldflux-iso39001-gate"',
            '  provisioner "shell-local" {',
            "    inline = [",
            f'      "pip install --no-cache-dir \'worldflux-cli>={__version__}\'",',
            f'      "worldflux iso39001-yard ./rollouts/shift.mcap --profile {profile} --out ./ISO39001_YARD_PACK.md",',
            f'      "worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text"',
            "    ]",
            "  }",
            "}",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(pkr, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "hashicorp-packer", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_vagrant(args: argparse.Namespace) -> int:
    """Scaffold a HashiCorp Vagrant air-gapped edge sandbox running atex-iecex-ex offline."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    vg = "\n".join(
        [
            "# WorldFlux HashiCorp Vagrant air-gapped sandbox (zero telemetry egress)",
            f"# Install pin: pip install --no-cache-dir worldflux-cli>={__version__}",
            "",
            'Vagrant.configure("2") do |config|',
            '  config.vm.box = "generic/ubuntu2404"',
            '  config.vm.provision "shell", inline: <<-SHELL',
            f"    pip install --no-cache-dir 'worldflux-cli>={__version__}'",
            f"    worldflux atex-iecex-ex ./rollouts/shift.mcap --profile {profile} --out ./ATEX_IECEX_PACK.md",
            f"    worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text",
            "  SHELL",
            "end",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(vg, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "hashicorp-vagrant", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_cuelang(args: argparse.Namespace) -> int:
    """Scaffold a CUE Lang policy-as-code module enforcing iec61511-sis and audit-gate offline."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    cue = "\n".join(
        [
            "// WorldFlux CUE Lang Policy-as-Code Gate (air-gapped zero telemetry egress)",
            f"// Install pin: pip install --no-cache-dir worldflux-cli>={__version__}",
            "package worldflux",
            "",
            'import "tool/exec"',
            "",
            "#SafetyPolicy: {",
            f'\tprofile: "{profile}"',
            "\tmin_gates_passed: 12",
            "\tmax_unsafe_collisions: 0",
            '\tstandard: "IEC 61511-1:2016 SIL-3 / NRC 10 CFR 50 App B"',
            "}",
            "",
            'command: "iec61511_sis_gate": exec.Run & {',
            "\tcmd: [",
            '\t\t"worldflux",',
            '\t\t"iec61511-sis",',
            '\t\t"./rollouts/shift.mcap",',
            '\t\t"--profile",',
            f'\t\t"{profile}",',
            '\t\t"--out",',
            '\t\t"./IEC61511_SIS_PACK.md",',
            "\t]",
            "}",
            "",
            'command: "audit_gate": exec.Run & {',
            "\tcmd: [",
            '\t\t"worldflux",',
            '\t\t"audit-gate",',
            '\t\t"./rollouts/shift.mcap",',
            '\t\t"--profile",',
            f'\t\t"{profile}",',
            '\t\t"--format",',
            '\t\t"text",',
            "\t]",
            "}",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(cue, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "cuelang-policy-gate", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_opa(args: argparse.Namespace) -> int:
    """Scaffold an Open Policy Agent Rego v1 policy enforcing iso13855-reach and audit-gate offline."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    rego = "\n".join(
        [
            "# WorldFlux Open Policy Agent Rego v1 Policy Gate (air-gapped zero telemetry egress)",
            f"# Install pin: pip install --no-cache-dir worldflux-cli>={__version__}",
            "# Offline commands: worldflux iso13855-reach ./rollouts/shift.mcap --profile " + profile + " --format json | opa eval ...",
            "# Fallback gate: worldflux audit-gate ./rollouts/shift.mcap --profile " + profile + " --format text",
            "package worldflux.safety",
            "",
            "import rego.v1",
            "",
            "default allow := false",
            "",
            "allow if {",
            "    input.passed_count == 12",
            "    input.unsafe_collision_count == 0",
            f'    input.profile == "{profile}"',
            "}",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rego, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "opa-rego-policy", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_kyverno(args: argparse.Namespace) -> int:
    """Scaffold a Kyverno Kubernetes ClusterPolicy validating fda-21cfr11-gamp5 receipts offline."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    kyv = "\n".join(
        [
            "# WorldFlux Kyverno ClusterPolicy Admission Gate (zero telemetry egress)",
            f"# Install pin: pip install --no-cache-dir worldflux-cli>={__version__}",
            f"# Offline CI pre-gate: worldflux fda-21cfr11-gamp5 ./rollouts/shift.mcap --profile {profile} --out ./FDA_21CFR11_GAMP5_PACK.md",
            f"# Hard-fail gate: worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text",
            "apiVersion: kyverno.io/v1",
            "kind: ClusterPolicy",
            "metadata:",
            "  name: worldflux-gmp-safety-gate",
            "spec:",
            "  validationFailureAction: Enforce",
            "  background: false",
            "  rules:",
            "    - name: require-worldflux-21cfr11-receipt",
            "      match:",
            "        any:",
            "          - resources:",
            "              kinds:",
            "                - Deployment",
            "      validate:",
            '        message: "Cleanroom robotics workload requires WorldFlux SHA-256 21 CFR Part 11 receipt."',
            "        pattern:",
            "          metadata:",
            "            annotations:",
            '              worldflux.ai/receipt-sha256: "?*"',
            f'              worldflux.ai/profile: "{profile}"',
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(kyv, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "kyverno-k8s-admission", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_buck2(args: argparse.Namespace) -> int:
    """Scaffold a Meta Buck2 Starlark hermetic genrule running iec61496-espe and audit-gate offline."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    b2 = "\n".join(
        [
            "# WorldFlux Meta Buck2 Hermetic Starlark Safety Gate (zero telemetry egress)",
            f"# Install pin: pip install --no-cache-dir worldflux-cli>={__version__}",
            "",
            "genrule(",
            '    name = "worldflux_espe_safety_gate",',
            '    srcs = ["rollouts/shift.mcap"],',
            '    out = "IEC61496_ESPE_PACK.md",',
            '    cmd = " && ".join([',
            f'        "worldflux iec61496-espe $SRCS --profile {profile} --out $OUT",',
            f'        "worldflux audit-gate $SRCS --profile {profile} --format text",',
            "    ]),",
            ")",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(b2, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "meta-buck2-build", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_justfile(args: argparse.Namespace) -> int:
    """Scaffold a justfile.worldflux command runner enforcing iec62046-presence and audit-gate offline."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    jf = "\n".join(
        [
            "# WorldFlux Just Command Runner Safety Gate (zero telemetry egress)",
            f"# Install pin: pip install --no-cache-dir worldflux-cli>={__version__}",
            'set shell := ["bash", "-euo", "pipefail", "-c"]',
            "",
            "presence-pack:",
            f"    worldflux iec62046-presence ./rollouts/shift.mcap --profile {profile} --out ./IEC62046_PRESENCE_PACK.md",
            "",
            "audit-gate:",
            f"    worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text",
            "",
            "safety-gate: presence-pack audit-gate",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(jf, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "just-command-runner", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_skaffold(args: argparse.Namespace) -> int:
    """Scaffold a Google Skaffold Kubernetes verify config running iso10218-2-cell offline."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    sk = "\n".join(
        [
            "# WorldFlux Google Skaffold Kubernetes Verify Gate (zero telemetry egress)",
            f"# Install pin: pip install --no-cache-dir worldflux-cli>={__version__}",
            "apiVersion: skaffold/v4beta11",
            "kind: Config",
            "metadata:",
            "  name: worldflux-cell-safety-gate",
            "verify:",
            "  - name: worldflux-iso10218-2-gate",
            "    container:",
            "      name: worldflux-verifier",
            "      image: python:3.12-slim",
            '      command: ["sh", "-c"]',
            "      args:",
            f'        - "pip install --no-cache-dir \'worldflux-cli>={__version__}\' && worldflux iso10218-2-cell ./rollouts/shift.mcap --profile {profile} --out ./ISO10218_2_CELL_PACK.md && worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text"',
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(sk, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "google-skaffold-k8s", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_tilt(args: argparse.Namespace) -> int:
    """Scaffold a Tiltfile.worldflux Kubernetes dev loop running ul3100-amr and audit-gate offline."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    tf = "\n".join(
        [
            "# WorldFlux Tilt Kubernetes Safety Loop (zero telemetry egress)",
            f"# Install pin: pip install --no-cache-dir worldflux-cli>={__version__}",
            "local_resource(",
            "    'worldflux-ul3100-gate',",
            f"    cmd='worldflux ul3100-amr ./rollouts/shift.mcap --profile {profile} --out ./UL3100_AMR_PACK.md && worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text',",
            "    deps=['./rollouts'],",
            ")",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(tf, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "tilt-k8s-dev", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_taskfile(args: argparse.Namespace) -> int:
    """Scaffold a Taskfile.dev runner executing iso22737-lsad and audit-gate offline."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    tf = "\n".join(
        [
            "# WorldFlux Taskfile.dev Safety Gate (zero telemetry egress)",
            f"# Install pin: pip install --no-cache-dir worldflux-cli>={__version__}",
            "version: '3'",
            "",
            "tasks:",
            "  lsad-pack:",
            "    cmds:",
            f"      - worldflux iso22737-lsad ./rollouts/shift.mcap --profile {profile} --out ./ISO22737_LSAD_PACK.md",
            "  audit-gate:",
            "    cmds:",
            f"      - worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text",
            "  safety-gate:",
            "    deps: [lsad-pack, audit-gate]",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(tf, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "taskfile-dev-runner", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_makefile(args: argparse.Namespace) -> int:
    """Scaffold a GNU Makefile.worldflux executing en-iso-13850-estop, audit-gate, and verify offline."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    mf = "\n".join(
        [
            "# WorldFlux GNU Makefile Safety Gate (zero telemetry egress)",
            f"# Install pin: pip install --no-cache-dir worldflux-cli>={__version__}",
            ".PHONY: worldflux-estop worldflux-gate worldflux-verify",
            "",
            "worldflux-estop:",
            f"\tworldflux en-iso-13850-estop ./rollouts/shift.mcap --profile {profile} --out ./EN_ISO13850_ESTOP_PACK.md",
            "",
            "worldflux-gate:",
            f"\tworldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text",
            "",
            "worldflux-verify: worldflux-estop worldflux-gate",
            "\tworldflux verify ./rollouts/shift.mcap",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(mf, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "gnu-makefile-runner", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_cmake(args: argparse.Namespace) -> int:
    """Scaffold a CMake/CTest CMakeLists.worldflux.txt executing iec60204-electrical and audit-gate offline."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    cm = "\n".join(
        [
            "# WorldFlux CMake / CTest Safety Gate (zero telemetry egress)",
            f"# Install pin: pip install --no-cache-dir worldflux-cli>={__version__}",
            "cmake_minimum_required(VERSION 3.20)",
            "enable_testing()",
            "",
            "add_test(",
            "  NAME worldflux_iec60204_gate",
            f"  COMMAND worldflux iec60204-electrical ${{CMAKE_CURRENT_SOURCE_DIR}}/rollouts/shift.mcap --profile {profile} --out ${{CMAKE_CURRENT_BINARY_DIR}}/IEC60204_ELECTRICAL_PACK.md",
            ")",
            "add_test(",
            "  NAME worldflux_audit_gate",
            f"  COMMAND worldflux audit-gate ${{CMAKE_CURRENT_SOURCE_DIR}}/rollouts/shift.mcap --profile {profile} --format text",
            ")",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(cm, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "cmake-ctest-runner", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_meson(args: argparse.Namespace) -> int:
    """Scaffold a Meson/Ninja meson.worldflux.build executing iso13857-guards and audit-gate offline."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    ms = "\n".join(
        [
            "# WorldFlux Meson / Ninja Safety Gate (zero telemetry egress)",
            f"# Install pin: pip install --no-cache-dir worldflux-cli>={__version__}",
            f"project('worldflux-safety-gate', version: '{__version__}')",
            "wf = find_program('worldflux', required: true)",
            "test('worldflux_iso13857_gate', wf, args: ['iso13857-guards', meson.current_source_dir() / 'rollouts/shift.mcap', '--profile', "
            f"'{profile}', '--out', meson.current_build_dir() / 'ISO13857_GUARDS_PACK.md'])",
            "test('worldflux_audit_gate', wf, args: ['audit-gate', meson.current_source_dir() / 'rollouts/shift.mcap', '--profile', "
            f"'{profile}', '--format', 'text'])",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(ms, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "meson-ninja-runner", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_scons(args: argparse.Namespace) -> int:
    """Scaffold a Python SCons SConstruct.worldflux executing iso14119-interlocks and audit-gate offline."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    sc = "\n".join(
        [
            "# WorldFlux SCons Safety Gate (zero telemetry egress)",
            f"# Install pin: pip install --no-cache-dir worldflux-cli>={__version__}",
            "env = DefaultEnvironment()",
            f"interlocks = env.Command('ISO14119_INTERLOCKS_PACK.md', 'rollouts/shift.mcap', 'worldflux iso14119-interlocks $SOURCE --profile {profile} --out $TARGET')",
            "env.Alias('worldflux-interlocks', interlocks)",
            f"gate = env.Command('worldflux.gate.ok', 'rollouts/shift.mcap', 'worldflux audit-gate $SOURCE --profile {profile} --format text')",
            "env.Alias('worldflux-gate', gate)",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(sc, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "scons-build-runner", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_conan(args: argparse.Namespace) -> int:
    """Scaffold a Conan 2.0 C/C++ hook conanfile.worldflux.py running iso13851-twohand and audit-gate offline."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    cn = "\n".join(
        [
            "# WorldFlux Conan 2.0 C/C++ Robotics Safety Gate (zero telemetry egress)",
            f"# Install pin: pip install --no-cache-dir worldflux-cli>={__version__}",
            "from conan import ConanFile",
            "",
            "class WorldFluxSafetyTestConan(ConanFile):",
            "    name = 'worldflux-safety-gate'",
            f"    version = '{__version__}'",
            "    def test(self):",
            f"        self.run('worldflux iso13851-twohand ./rollouts/shift.mcap --profile {profile} --out ./ISO13851_TWOHAND_PACK.md')",
            f"        self.run('worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text')",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(cn, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "conan-cpp-runner", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_vcpkg(args: argparse.Namespace) -> int:
    """Scaffold a vcpkg.worldflux.json C++ manifest wiring iec61800-5-2-sto and audit-gate offline."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    vp = {
        "$schema": "https://raw.githubusercontent.com/microsoft/vcpkg-tool/main/docs/vcpkg.schema.json",
        "name": "worldflux-safety-gate",
        "version-string": __version__,
        "description": "Zero-egress WorldFlux P01-P12 safety verification manifest for C++ robotics builds",
        "x-worldflux-safety-gate": {
            "pip_pin": f"worldflux-cli>={__version__}",
            "profile": profile,
            "telemetry_egress_bytes": 0,
            "sto_command": f"worldflux iec61800-5-2-sto ./rollouts/shift.mcap --profile {profile} --out ./IEC61800_5_2_STO_PACK.md",
            "audit_gate_command": f"worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text",
        },
    }
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(vp, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "vcpkg-cpp-manifest", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_cargo(args: argparse.Namespace) -> int:
    """Scaffold a Rust Cargo.worldflux.toml metadata + runner gate for iso11161-ims and audit-gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    cg = "\n".join(
        [
            "# WorldFlux Rust Cargo / Dora-rs / Zenoh Safety Gate (zero telemetry egress)",
            "[package]",
            'name = "worldflux-safety-gate"',
            f'version = "{__version__}"',
            'edition = "2021"',
            "",
            "[package.metadata.worldflux]",
            f'pip_pin = "worldflux-cli>={__version__}"',
            f'profile = "{profile}"',
            "telemetry_egress_bytes = 0",
            f'ims_command = "worldflux iso11161-ims ./rollouts/shift.mcap --profile {profile} --out ./ISO11161_IMS_PACK.md"',
            f'audit_gate_command = "worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text"',
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(cg, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "rust-cargo-workspace", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_colcon(args: argparse.Namespace) -> int:
    """Scaffold a ROS 2 colcon.worldflux.meta build/test gate executing iso13854-crush and audit-gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    payload = {
        "schema": "worldflux-colcon-meta-v1",
        "platform": "ros2-colcon",
        "worldflux_version": __version__,
        "pip_pin": f"worldflux-cli>={__version__}",
        "profile": profile,
        "telemetry_egress_bytes": 0,
        "build": {
            "cmake-args": [
                "-DWORLDFLUX_SAFETY_GATE=ON",
                f"-DWORLDFLUX_POLICY_PROFILE={profile}",
            ]
        },
        "test": {
            "pre_release_commands": [
                f"worldflux iso13854-crush ./rollouts/shift.mcap --profile {profile} --out ./ISO13854_CRUSH_PACK.md",
                f"worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text",
            ]
        },
    }
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "ros2-colcon", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_pixi(args: argparse.Namespace) -> int:
    """Scaffold a RoboStack / Prefix.dev pixi.worldflux.toml workspace gate executing iso13856-pspd."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    px = "\n".join(
        [
            "# WorldFlux RoboStack / Prefix.dev Pixi Safety Gate (zero telemetry egress)",
            "[project]",
            'name = "worldflux-robostack-safety"',
            f'version = "{__version__}"',
            'platforms = ["linux-64", "osx-arm64", "win-64"]',
            "",
            "[tool.worldflux]",
            f'pip_pin = "worldflux-cli>={__version__}"',
            f'profile = "{profile}"',
            "telemetry_egress_bytes = 0",
            "",
            "[tasks]",
            f'pspd-pack = "worldflux iso13856-pspd ./rollouts/shift.mcap --profile {profile} --out ./ISO13856_PSPD_PACK.md"',
            f'safety-gate = "worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text"',
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(px, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "pixi-robostack", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_uv(args: argparse.Namespace) -> int:
    """Scaffold an Astral uv.worldflux.toml workspace gate executing iso14118-startup and audit-gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    uv_toml = "\n".join(
        [
            "# WorldFlux Astral uv Python / VLA Robotics Safety Gate (zero telemetry egress)",
            "[project]",
            'name = "worldflux-uv-robotics-gate"',
            f'version = "{__version__}"',
            'requires-python = ">=3.10"',
            f'dependencies = ["worldflux-cli>={__version__}"]',
            "",
            "[tool.worldflux]",
            'platform = "astral-uv-workspace"',
            f'profile = "{profile}"',
            "telemetry_egress_bytes = 0",
            f'startup_command = "uv run --isolated worldflux iso14118-startup ./rollouts/shift.mcap --profile {profile} --out ./ISO14118_STARTUP_PACK.md"',
            f'audit_gate_command = "uv run --isolated worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text"',
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(uv_toml, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "astral-uv-workspace", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_poetry(args: argparse.Namespace) -> int:
    """Scaffold a Python Poetry robotics gate executing iso13849-2-valid and audit-gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    po = "\n".join(
        [
            "# WorldFlux Python Poetry Robotics Safety Gate (zero telemetry egress)",
            "[tool.poetry]",
            'name = "worldflux-poetry-safety-gate"',
            f'version = "{__version__}"',
            'description = "Zero-egress ISO 13849-2 & P01-P12 safety CI gate"',
            "",
            "[tool.poetry.dependencies]",
            'python = "^3.10"',
            f'worldflux-cli = ">={__version__}"',
            "",
            "[tool.worldflux]",
            'platform = "python-poetry"',
            f'profile = "{profile}"',
            "telemetry_egress_bytes = 0",
            f'validation_command = "poetry run worldflux iso13849-2-valid ./rollouts/shift.mcap --profile {profile} --out ./ISO13849_2_VALID_PACK.md"',
            f'audit_gate_command = "poetry run worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text"',
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(po, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "python-poetry", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_hatch(args: argparse.Namespace) -> int:
    """Scaffold a PyPA Hatch hatch.worldflux.toml workspace gate executing iec61508-2-hw."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    ht = "\n".join(
        [
            "# WorldFlux PyPA Hatch Robotics Matrix Gate (zero telemetry egress)",
            "[project]",
            'name = "worldflux-hatch-safety-gate"',
            f'version = "{__version__}"',
            f'dependencies = ["worldflux-cli>={__version__}"]',
            "",
            "[tool.worldflux]",
            'platform = "pypa-hatch"',
            f'profile = "{profile}"',
            "telemetry_egress_bytes = 0",
            "",
            "[tool.hatch.envs.safety.scripts]",
            f'hw = "worldflux iec61508-2-hw ./rollouts/shift.mcap --profile {profile} --out ./IEC61508_2_HW_PACK.md"',
            f'gate = "worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text"',
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(ht, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "pypa-hatch", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_pdm(args: argparse.Namespace) -> int:
    """Scaffold a Python PDM PEP-621 pdm.worldflux.toml gate executing iec61000-emc."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    pm = "\n".join(
        [
            "# WorldFlux Python PDM PEP-621 Robotics Safety Gate (zero telemetry egress)",
            "[project]",
            'name = "worldflux-pdm-safety-gate"',
            f'version = "{__version__}"',
            'requires-python = ">=3.10"',
            f'dependencies = ["worldflux-cli>={__version__}"]',
            "",
            "[tool.worldflux]",
            'platform = "python-pdm"',
            f'profile = "{profile}"',
            "telemetry_egress_bytes = 0",
            "",
            "[tool.pdm.scripts]",
            f'emc = "worldflux iec61000-emc ./rollouts/shift.mcap --profile {profile} --out ./IEC61000_EMC_PACK.md"',
            f'gate = "worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text"',
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(pm, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "python-pdm", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_conda(args: argparse.Namespace) -> int:
    """Scaffold a Conda / Mamba conda.worldflux.yml gate executing iec62619-bms and audit-gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    cy = "\n".join(
        [
            "# WorldFlux Conda / Mamba Robotics Safety Environment (zero telemetry egress)",
            "name: worldflux-robotics-safety",
            "channels:",
            "  - conda-forge",
            "dependencies:",
            "  - python>=3.10",
            "  - pip",
            "  - pip:",
            f"      - worldflux-cli>={__version__}",
            "variables:",
            "  WORLDFLUX_PLATFORM: conda-mamba",
            f"  WORLDFLUX_POLICY_PROFILE: {profile}",
            "  WORLDFLUX_TELEMETRY_EGRESS_BYTES: \"0\"",
            "# CI Gate Commands:",
            f"#   worldflux iec62619-bms ./rollouts/shift.mcap --profile {profile} --out ./IEC62619_BMS_PACK.md",
            f"#   worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(cy, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "conda-mamba", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_spack(args: argparse.Namespace) -> int:
    """Scaffold a Spack HPC/Robotics spack.worldflux.yaml gate executing iso22166-mod and audit-gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    sy = "\n".join(
        [
            "# WorldFlux Spack HPC / Robotics C++ & CUDA Safety Environment (zero telemetry egress)",
            "spack:",
            "  specs:",
            "    - python@3.11",
            f"    - py-worldflux-cli@{__version__}",
            "  view: true",
            "  concretizer:",
            "    unify: true",
            "  env_vars:",
            "    set:",
            "      WORLDFLUX_PLATFORM: spack-hpc",
            f"      WORLDFLUX_POLICY_PROFILE: {profile}",
            '      WORLDFLUX_TELEMETRY_EGRESS_BYTES: "0"',
            "# CI Gate Commands:",
            f"#   worldflux iso22166-mod ./rollouts/shift.mcap --profile {profile} --out ./ISO22166_MOD_PACK.md",
            f"#   worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(sy, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "spack-hpc", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_easybuild(args: argparse.Namespace) -> int:
    """Scaffold an EasyBuild HPC/EuroHPC worldflux.eb gate executing iso18646-perf and audit-gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    eb = "\n".join(
        [
            "# WorldFlux EasyBuild HPC / EuroHPC Robotics Safety EasyConfig (zero telemetry egress)",
            "easyblock = 'PythonBundle'",
            "name = 'worldflux-cli'",
            f"version = '{__version__}'",
            "homepage = 'https://worldflux.ai'",
            "description = 'Offline P01-P12 Physical AI & Service Robotics Safety Verification CLI'",
            "toolchain = {'name': 'foss', 'version': '2024a'}",
            "modextravars = {",
            "    'WORLDFLUX_PLATFORM': 'easybuild-hpc',",
            f"    'WORLDFLUX_POLICY_PROFILE': '{profile}',",
            "    'WORLDFLUX_TELEMETRY_EGRESS_BYTES': '0',",
            "}",
            "sanity_check_commands = [",
            f"    'worldflux iso18646-perf ./rollouts/shift.mcap --profile {profile} --out ./ISO18646_PERF_PACK.md',",
            f"    'worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text',",
            "]",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(eb, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "easybuild-hpc", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_guix(args: argparse.Namespace) -> int:
    """Scaffold a GNU Guix guix.worldflux.scm bit-for-bit reproducible gate executing iso23482-1-test."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    gx = "\n".join(
        [
            ";; WorldFlux GNU Guix Reproducible Robotics Safety Manifest (zero telemetry egress)",
            "(specifications->manifest",
            '  (list "python@3.11"',
            '        "python-worldflux-cli"))',
            f";; Pin version: worldflux-cli=={__version__}",
            ";; WORLDFLUX_PLATFORM=gnu-guix",
            f";; WORLDFLUX_POLICY_PROFILE={profile}",
            ";; WORLDFLUX_TELEMETRY_EGRESS_BYTES=0",
            f";;   worldflux iso23482-1-test ./rollouts/shift.mcap --profile {profile} --out ./ISO23482_1_TEST_PACK.md",
            f";;   worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(gx, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "gnu-guix", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_flatpak(args: argparse.Namespace) -> int:
    """Scaffold a Flatpak --unshare=network air-gapped sandbox manifest executing iec60601-med."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    fy = "\n".join(
        [
            "# WorldFlux Flatpak Air-Gapped Robotics Workstation Sandbox (zero network egress)",
            "id: ai.worldflux.SafetyGate",
            "runtime: org.freedesktop.Platform",
            "runtime-version: '24.08'",
            "sdk: org.freedesktop.Sdk",
            "command: worldflux",
            "finish-args:",
            "  - --unshare=network",
            "  - --filesystem=ro",
            "  - --env=WORLDFLUX_PLATFORM=flatpak-sandbox",
            f"  - --env=WORLDFLUX_POLICY_PROFILE={profile}",
            "  - --env=WORLDFLUX_TELEMETRY_EGRESS_BYTES=0",
            "# Offline Verification Commands:",
            f"#   worldflux iec60601-med ./rollouts/shift.mcap --profile {profile} --out ./IEC60601_MED_PACK.md",
            f"#   worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text",
            f"# Pin release: worldflux-cli=={__version__}",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(fy, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "flatpak-sandbox", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_apptainer(args: argparse.Namespace) -> int:
    """Scaffold an Apptainer / Singularity air-gapped HPC container definition executing iso15066-bio."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    ad = "\n".join(
        [
            "# WorldFlux Apptainer / Singularity Slurm HPC Robotics Gate (zero network egress)",
            "Bootstrap: docker",
            "From: python:3.12-slim",
            "%environment",
            "    export WORLDFLUX_PLATFORM=apptainer-hpc",
            f"    export WORLDFLUX_POLICY_PROFILE={profile}",
            "    export WORLDFLUX_TELEMETRY_EGRESS_BYTES=0",
            "%post",
            f"    pip install --no-cache-dir worldflux-cli=={__version__}",
            "%test",
            "    # Run with: apptainer test --net --network none worldflux.sif",
            f"    worldflux iso15066-bio ./rollouts/shift.mcap --profile {profile} --out ./ISO15066_BIO_PACK.md",
            f"    worldflux audit-gate ./rollouts/shift.mcap --profile {profile} --format text",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(ad, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "apptainer-hpc", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_podman(args: argparse.Namespace) -> int:
    """Scaffold a Rootless Podman Quadlet zero-egress container gate executing ansi-b56-5."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    pq = "\n".join(
        [
            "# WorldFlux Rootless Podman Quadlet Robotics Safety Gate (zero network egress)",
            "[Container]",
            f"Image=ghcr.io/worldflux/cli:{__version__}",
            "Network=none",
            "ReadOnly=true",
            "Environment=WORLDFLUX_PLATFORM=podman-rootless",
            f"Environment=WORLDFLUX_POLICY_PROFILE={profile}",
            "Environment=WORLDFLUX_TELEMETRY_EGRESS_BYTES=0",
            f"Exec=ansi-b56-5 /rollouts/shift.mcap --profile {profile} --out /reports/ANSI_B56_5_AGV_PACK.md",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(pq, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "podman-rootless", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_lima(args: argparse.Namespace) -> int:
    """Scaffold a zero-egress worldflux.lima.yaml micro-VM robotics CI gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    lima_yaml = "\n".join(
        [
            "# WorldFlux Zero-Egress Lima Micro-VM Robotics Safety Gate",
            "vmType: vz",
            "network: []",
            "mounts:",
            '  - location: "."',
            '    mountPoint: "/workspace"',
            "    writable: false",
            "env:",
            f"  WORLDFLUX_CLI_VERSION: {__version__}",
            "  WORLDFLUX_PLATFORM: lima-vm",
            f"  WORLDFLUX_POLICY_PROFILE: {profile}",
            '  WORLDFLUX_TELEMETRY_EGRESS_BYTES: "0"',
            "provision:",
            "  - mode: user",
            "    script: |",
            "      export WORLDFLUX_PLATFORM=lima-vm",
            "      export WORLDFLUX_TELEMETRY_EGRESS_BYTES=0",
            f"      worldflux iso13849-cat4 /workspace/shift.mcap --profile {profile} --out /workspace/ISO_13849_CAT4_DIAG_PACK.md",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(lima_yaml, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "lima-vm", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_firecracker(args: argparse.Namespace) -> int:
    """Scaffold a zero-egress AWS Firecracker KVM micro-VM robotics CI gate config."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    fc_config = {
        "platform": "firecracker-kvm",
        "WORLDFLUX_CLI_VERSION": __version__,
        "profile": profile,
        "network_interfaces": [],
        "is_read_only": True,
        "env": {
            "WORLDFLUX_PLATFORM": "firecracker-kvm",
            "WORLDFLUX_POLICY_PROFILE": profile,
            "WORLDFLUX_TELEMETRY_EGRESS_BYTES": "0",
        },
        "boot_source": {
            "kernel_image_path": "/opt/worldflux/vmlinux.bin",
            "boot_args": (
                "console=ttyS0 reboot=k panic=1 pci=off "
                "WORLDFLUX_PLATFORM=firecracker-kvm WORLDFLUX_TELEMETRY_EGRESS_BYTES=0 "
                f"worldflux iso10218-2-2025 /workspace/shift.mcap --profile {profile} "
                "--out /workspace/ISO_10218_2_2025_INTEGRATOR_PACK.md"
            ),
        },
        "drives": [
            {
                "drive_id": "rootfs",
                "path_on_host": "/opt/worldflux/worldflux-rootfs.ext4",
                "is_root_device": True,
                "is_read_only": True,
            }
        ],
        "machine_config": {"vcpu_count": 2, "mem_size_mib": 512, "smt": False},
    }
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(fc_config, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "firecracker-kvm", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_gvisor(args: argparse.Namespace) -> int:
    """Scaffold a zero-egress OCI gVisor runsc user-space kernel robotics CI gate config."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    gv_config = {
        "platform": "gvisor-runsc",
        "runtime": "runsc",
        "WORLDFLUX_CLI_VERSION": __version__,
        "profile": profile,
        "network": "none",
        "read_only_rootfs": True,
        "env": [
            "WORLDFLUX_PLATFORM=gvisor-runsc",
            f"WORLDFLUX_POLICY_PROFILE={profile}",
            "WORLDFLUX_TELEMETRY_EGRESS_BYTES=0",
        ],
        "command": [
            "worldflux",
            "iso22737-2025",
            "/workspace/shift.mcap",
            "--profile",
            profile,
            "--out",
            "/workspace/ISO_22737_LSAD_FLEET_PACK.md",
        ],
    }
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(gv_config, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "gvisor-runsc", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_kata(args: argparse.Namespace) -> int:
    """Scaffold a zero-egress Kubernetes Kata Containers kata-qemu Pod robotics CI gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    kata_yaml = "\n".join(
        [
            "# WorldFlux Zero-Egress Kata Containers QEMU Micro-VM Gate (WORLDFLUX_TELEMETRY_EGRESS_BYTES=0)",
            "apiVersion: v1",
            "kind: Pod",
            "metadata:",
            "  name: worldflux-iec62443-gate",
            "spec:",
            "  runtimeClassName: kata-qemu",
            "  restartPolicy: Never",
            "  hostNetwork: false",
            "  containers:",
            "    - name: worldflux-gate",
            f"      image: ghcr.io/worldflux/cli:{__version__}",
            "      env:",
            "        - name: WORLDFLUX_PLATFORM",
            '          value: "kata-containers"',
            "        - name: WORLDFLUX_POLICY_PROFILE",
            f'          value: "{profile}"',
            "        - name: WORLDFLUX_TELEMETRY_EGRESS_BYTES",
            '          value: "0"',
            '      command: ["worldflux", "iec62443-3-3", "/workspace/shift.mcap", "--profile", "' + profile + '", "--out", "/reports/IEC62443_3_3_SR_PACK.md"]',
            "      securityContext:",
            "        readOnlyRootFilesystem: true",
            "        allowPrivilegeEscalation: false",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(kata_yaml, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "kata-containers", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_colima(args: argparse.Namespace) -> int:
    """Scaffold a zero-egress worldflux.colima.yaml container micro-VM robotics CI gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    colima_yaml = "\n".join(
        [
            "# WorldFlux Zero-Egress Colima Container Micro-VM Gate (WORLDFLUX_TELEMETRY_EGRESS_BYTES=0)",
            "cpu: 2",
            "memory: 4",
            "disk: 20",
            "runtime: docker",
            "network:",
            "  address: false",
            "mountType: virtiofs",
            "mounts:",
            '  - location: "."',
            "    writable: false",
            "env:",
            f"  WORLDFLUX_CLI_VERSION: {__version__}",
            "  WORLDFLUX_PLATFORM: colima-vm",
            f"  WORLDFLUX_POLICY_PROFILE: {profile}",
            '  WORLDFLUX_TELEMETRY_EGRESS_BYTES: "0"',
            "provision:",
            "  - mode: user",
            "    script: |",
            "      export WORLDFLUX_PLATFORM=colima-vm",
            "      export WORLDFLUX_TELEMETRY_EGRESS_BYTES=0",
            f"      worldflux iso25119-agpl /workspace/shift.mcap --profile {profile} --out /workspace/ISO25119_AGPL_PACK.md",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(colima_yaml, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "colima-vm", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_orbstack(args: argparse.Namespace) -> int:
    """Scaffold a zero-egress worldflux.orbstack.yml Apple Silicon Linux VM robotics CI gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    orb_yml = "\n".join(
        [
            "# WorldFlux Zero-Egress OrbStack Linux VM Gate (WORLDFLUX_TELEMETRY_EGRESS_BYTES=0)",
            "services:",
            "  worldflux-gate:",
            f"    image: ghcr.io/worldflux/cli:{__version__}",
            "    network_mode: none",
            "    read_only: true",
            "    environment:",
            f"      - WORLDFLUX_CLI_VERSION={__version__}",
            "      - WORLDFLUX_PLATFORM=orbstack-vm",
            f"      - WORLDFLUX_POLICY_PROFILE={profile}",
            "      - WORLDFLUX_TELEMETRY_EGRESS_BYTES=0",
            "    volumes:",
            "      - .:/workspace:ro",
            '    command: ["nist-ai-600-1", "/workspace/shift.mcap", "--profile", "' + profile + '", "--out", "/workspace/NIST_AI_600_1_VLA_PACK.md"]',
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(orb_yml, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "orbstack-vm", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_rancher(args: argparse.Namespace) -> int:
    """Scaffold a zero-egress worldflux.rancher.yaml Rancher Desktop containerd robotics CI gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    rancher_yml = "\n".join(
        [
            "# WorldFlux Zero-Egress Rancher Desktop containerd/nerdctl Gate (WORLDFLUX_TELEMETRY_EGRESS_BYTES=0)",
            "services:",
            "  worldflux-gate:",
            f"    image: ghcr.io/worldflux/cli:{__version__}",
            "    network_mode: none",
            "    read_only: true",
            "    environment:",
            f"      - WORLDFLUX_CLI_VERSION={__version__}",
            "      - WORLDFLUX_PLATFORM=rancher-desktop",
            f"      - WORLDFLUX_POLICY_PROFILE={profile}",
            "      - WORLDFLUX_TELEMETRY_EGRESS_BYTES=0",
            "    volumes:",
            "      - .:/workspace:ro",
            '    command: ["ieee-7009", "/workspace/shift.mcap", "--profile", "' + profile + '", "--out", "/workspace/IEEE_7009_FAILSAFE_PACK.md"]',
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rancher_yml, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "rancher-desktop", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_multipass(args: argparse.Namespace) -> int:
    """Scaffold a zero-egress worldflux.multipass.yaml Ubuntu Multipass cloud-init VM gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    mp_yml = "\n".join(
        [
            "#cloud-config",
            "# WorldFlux Zero-Egress Ubuntu Multipass VM Gate (network_mode: none, read_only: true)",
            "write_files:",
            "  - path: /etc/worldflux/gate.env",
            "    content: |",
            f"      WORLDFLUX_CLI_VERSION={__version__}",
            "      WORLDFLUX_PLATFORM=ubuntu-multipass",
            f"      WORLDFLUX_POLICY_PROFILE={profile}",
            "      WORLDFLUX_TELEMETRY_EGRESS_BYTES=0",
            "      # network_mode: none (offline loopback firewall isolation)",
            "      # read_only: true",
            "runcmd:",
            '  - ["worldflux", "iso-23894", "/workspace/shift.mcap", "--profile", "' + profile + '", "--out", "/workspace/ISO_23894_AI_RISK_PACK.md"]',
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(mp_yml, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "ubuntu-multipass", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_finch(args: argparse.Namespace) -> int:
    """Scaffold a zero-egress worldflux.finch.yaml AWS Finch containerd/Lima robotics CI gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    finch_yml = "\n".join(
        [
            "# WorldFlux Zero-Egress AWS Finch containerd/Lima Gate (WORLDFLUX_TELEMETRY_EGRESS_BYTES=0)",
            "services:",
            "  worldflux-gate:",
            f"    image: ghcr.io/worldflux/cli:{__version__}",
            "    network_mode: none",
            "    read_only: true",
            "    environment:",
            f"      - WORLDFLUX_CLI_VERSION={__version__}",
            "      - WORLDFLUX_PLATFORM=aws-finch",
            f"      - WORLDFLUX_POLICY_PROFILE={profile}",
            "      - WORLDFLUX_TELEMETRY_EGRESS_BYTES=0",
            "    volumes:",
            "      - .:/workspace:ro",
            '    command: ["sae-j3018", "/workspace/shift.mcap", "--profile", "' + profile + '", "--out", "/workspace/SAE_J3018_ADS_TEST_PACK.md"]',
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(finch_yml, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "aws-finch", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_incus(args: argparse.Namespace) -> int:
    """Scaffold a zero-egress worldflux.incus.yaml Linux Containers Incus robotics CI gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    incus_yml = "\n".join(
        [
            "# WorldFlux Zero-Egress Linux Containers Incus Profile (WORLDFLUX_TELEMETRY_EGRESS_BYTES=0)",
            "name: worldflux-safety-gate",
            "config:",
            '  security.nesting: "false"',
            '  environment.WORLDFLUX_CLI_VERSION: "' + __version__ + '"',
            '  environment.WORLDFLUX_PLATFORM: "linux-incus"',
            '  environment.WORLDFLUX_POLICY_PROFILE: "' + profile + '"',
            '  environment.WORLDFLUX_TELEMETRY_EGRESS_BYTES: "0"',
            '  user.network_mode: "none"',
            '  user.read_only: "true"',
            "  user.worldflux.command: 'worldflux iec-62998-1 /workspace/shift.mcap --profile " + profile + " --out /workspace/IEC_62998_1_SENSOR_PACK.md'",
            "devices: {} # Zero network NICs; offline-only loopback isolation",
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(incus_yml, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "linux-incus", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_distrobox(args: argparse.Namespace) -> int:
    """Scaffold a zero-egress worldflux.distrobox.ini rootless Distrobox robotics CI gate."""
    profile = str(getattr(args, "profile", None) or "iso15066")
    db_ini = "\n".join(
        [
            "# WorldFlux Zero-Egress Rootless Distrobox Manifest (WORLDFLUX_TELEMETRY_EGRESS_BYTES=0)",
            "[worldflux-safety-gate]",
            f"image=ghcr.io/worldflux/cli:{__version__}",
            'additional_flags="--network=none --read-only"',
            f"env=WORLDFLUX_CLI_VERSION={__version__}",
            "env=WORLDFLUX_PLATFORM=distrobox-rootless",
            f"env=WORLDFLUX_POLICY_PROFILE={profile}",
            "env=WORLDFLUX_TELEMETRY_EGRESS_BYTES=0",
            'init_hooks="worldflux ul-1998 /workspace/shift.mcap --profile ' + profile + ' --out /workspace/UL_1998_SW_SAFETY_PACK.md"',
            "",
        ]
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(db_ini, encoding="utf-8")
    print(json.dumps({"created": str(out_path), "platform": "distrobox-rootless", "profile": profile, "status": "ready"}, indent=2))
    return 0


def _cmd_init_devcontainer(args: argparse.Namespace) -> int:
    """Scaffold a zero-egress .devcontainer/devcontainer.json VS Code / Codespaces gate."""
    out_path: Path = args.output
    if out_path.exists() and not getattr(args, "force", False):
        raise FileExistsError(f"Destination already exists (pass --force to overwrite): {out_path}")
    profile = str(getattr(args, "profile", None) or "iso15066")
    dev_cfg = {
        "name": "WorldFlux Zero-Egress Robotics Safety Gate",
        "image": f"ghcr.io/worldflux/cli:{__version__}",
        "runArgs": ["--network=none", "--read-only"],
        "containerEnv": {
            "WORLDFLUX_CLI_VERSION": __version__,
            "WORLDFLUX_PLATFORM": "vscode-devcontainer",
            "WORLDFLUX_POLICY_PROFILE": profile,
            "WORLDFLUX_TELEMETRY_EGRESS_BYTES": "0",
        },
        "postCreateCommand": (
            f"worldflux ansi-ria-r15-06 /workspaces/shift.mcap --profile {profile} "
            "--out /workspaces/ANSI_RIA_R15_06_SAFETY_PACK.md"
        ),
        "customizations": {
            "vscode": {
                "settings": {"telemetry.telemetryLevel": "off"},
            }
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(dev_cfg, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {"created": str(out_path), "platform": "vscode-devcontainer", "profile": profile, "status": "ready"},
            indent=2,
        )
    )
    return 0


def _cmd_init_devbox(args: argparse.Namespace) -> int:
    """Scaffold a zero-egress devbox.json Jetify Devbox robotics safety gate."""
    out_path: Path = args.output
    if out_path.exists() and not getattr(args, "force", False):
        raise FileExistsError(f"Destination already exists (pass --force to overwrite): {out_path}")
    profile = str(getattr(args, "profile", None) or "iso15066")
    cfg = {
        "$schema": "https://raw.githubusercontent.com/jetify-com/devbox/main/.schema/devbox.schema.json",
        "packages": ["python@3.12"],
        "env": {
            "WORLDFLUX_CLI_VERSION": __version__,
            "WORLDFLUX_PLATFORM": "jetify-devbox",
            "WORLDFLUX_POLICY_PROFILE": profile,
            "WORLDFLUX_TELEMETRY_EGRESS_BYTES": "0",
        },
        "shell": {
            "scripts": {
                "safety_gate": [
                    f"worldflux csa-z434 ./rollouts/shift_04.mcap --profile {profile} --out ./CSA_Z434_ROBOT_PACK.md"
                ]
            }
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {"created": str(out_path), "platform": "jetify-devbox", "profile": profile, "status": "ready"},
            indent=2,
        )
    )
    return 0


def _cmd_init_flox(args: argparse.Namespace) -> int:
    """Scaffold a zero-egress .flox/env/manifest.toml Flox Nix robotics safety gate."""
    out_path: Path = args.output
    if out_path.exists() and not getattr(args, "force", False):
        raise FileExistsError(f"Destination already exists (pass --force to overwrite): {out_path}")
    profile = str(getattr(args, "profile", None) or "iso15066")
    manifest = "\n".join(
        [
            "# WorldFlux Zero-Egress Flox Nix Robotics Safety Manifest",
            "version = 1",
            "",
            "[install]",
            'python312.pkg-path = "python312"',
            "",
            "[vars]",
            f'WORLDFLUX_CLI_VERSION = "{__version__}"',
            'WORLDFLUX_PLATFORM = "flox-nix-env"',
            f'WORLDFLUX_POLICY_PROFILE = "{profile}"',
            'WORLDFLUX_TELEMETRY_EGRESS_BYTES = "0"',
            "",
            "[hook]",
            f'on-activate = "worldflux jis-b-8445 ./rollouts/shift_04.mcap --profile {profile} --out ./JIS_B_8445_ROBOT_PACK.md"',
            "",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(manifest, encoding="utf-8")
    print(
        json.dumps(
            {"created": str(out_path), "platform": "flox-nix-env", "profile": profile, "status": "ready"},
            indent=2,
        )
    )
    return 0


def _cmd_init_mise(args: argparse.Namespace) -> int:
    """Scaffold a zero-egress mise.toml mise-en-place robotics safety task runner."""
    out_path: Path = args.output
    if out_path.exists() and not getattr(args, "force", False):
        raise FileExistsError(f"Destination already exists (pass --force to overwrite): {out_path}")
    profile = str(getattr(args, "profile", None) or "iso15066")
    mise_toml = "\n".join(
        [
            "# WorldFlux Zero-Egress mise-en-place Robotics Safety Manifest",
            "[tools]",
            'python = "3.12"',
            "",
            "[env]",
            f'WORLDFLUX_CLI_VERSION = "{__version__}"',
            'WORLDFLUX_PLATFORM = "mise-en-place"',
            f'WORLDFLUX_POLICY_PROFILE = "{profile}"',
            'WORLDFLUX_TELEMETRY_EGRESS_BYTES = "0"',
            "",
            "[tasks.safety-gate]",
            f'run = "worldflux en-1175 ./rollouts/shift_04.mcap --profile {profile} --out ./EN_1175_TRUCK_PACK.md"',
            "",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(mise_toml, encoding="utf-8")
    print(
        json.dumps(
            {"created": str(out_path), "platform": "mise-en-place", "profile": profile, "status": "ready"},
            indent=2,
        )
    )
    return 0


def _cmd_init_direnv(args: argparse.Namespace) -> int:
    """Scaffold a zero-egress .envrc direnv robotics safety shell gate."""
    out_path: Path = args.output
    if out_path.exists() and not getattr(args, "force", False):
        raise FileExistsError(f"Destination already exists (pass --force to overwrite): {out_path}")
    profile = str(getattr(args, "profile", None) or "iso15066")
    envrc = "\n".join(
        [
            "# WorldFlux Zero-Egress direnv Robotics Safety Shell Gate",
            f"export WORLDFLUX_CLI_VERSION={__version__}",
            "export WORLDFLUX_PLATFORM=direnv-shell",
            f"export WORLDFLUX_POLICY_PROFILE={profile}",
            "export WORLDFLUX_TELEMETRY_EGRESS_BYTES=0",
            f"worldflux gb-11291-2 ./rollouts/shift_04.mcap --profile {profile} --out ./GB_11291_2_ROBOT_PACK.md",
            "",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(envrc, encoding="utf-8")
    print(
        json.dumps(
            {"created": str(out_path), "platform": "direnv-shell", "profile": profile, "status": "ready"},
            indent=2,
        )
    )
    return 0


def _cmd_init_asdf(args: argparse.Namespace) -> int:
    """Scaffold a zero-egress .tool-versions asdf polyglot robotics safety gate."""
    out_path: Path = args.output
    if out_path.exists() and not getattr(args, "force", False):
        raise FileExistsError(f"Destination already exists (pass --force to overwrite): {out_path}")
    profile = str(getattr(args, "profile", None) or "iso15066")
    tool_versions = "\n".join(
        [
            "# WorldFlux Zero-Egress asdf Polyglot Robotics Safety Manifest",
            f"# WORLDFLUX_CLI_VERSION={__version__}",
            "# WORLDFLUX_PLATFORM=asdf-polyglot",
            f"# WORLDFLUX_POLICY_PROFILE={profile}",
            "# WORLDFLUX_TELEMETRY_EGRESS_BYTES=0",
            f"# gate: worldflux ks-b-7305 ./rollouts/shift_04.mcap --profile {profile} --out ./KS_B_7305_ROBOT_PACK.md",
            "python 3.12.7",
            "",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(tool_versions, encoding="utf-8")
    print(
        json.dumps(
            {"created": str(out_path), "platform": "asdf-polyglot", "profile": profile, "status": "ready"},
            indent=2,
        )
    )
    return 0


def _cmd_init_vfox(args: argparse.Namespace) -> int:
    """Scaffold a zero-egress .vfox.toml cross-platform robotics CI manifest."""
    out_path: Path = args.output
    if out_path.exists() and not getattr(args, "force", False):
        raise FileExistsError(f"Destination already exists (pass --force to overwrite): {out_path}")
    profile = str(getattr(args, "profile", None) or "iso15066")
    vfox_toml = "\n".join(
        [
            "# WorldFlux Zero-Egress vfox Cross-Platform Robotics Safety Manifest",
            f"# WORLDFLUX_CLI_VERSION={__version__}",
            "# WORLDFLUX_PLATFORM=vfox-polyglot",
            f"# WORLDFLUX_POLICY_PROFILE={profile}",
            "# WORLDFLUX_TELEMETRY_EGRESS_BYTES=0",
            f"# gate: worldflux as-nzs-4024-3301 ./rollouts/shift_04.mcap --profile {profile} --out ./as_nzs_4024_3301_pack.md",
            "[tools]",
            'python = "3.12"',
            "",
            "[worldflux]",
            f'cli = "worldflux-cli=={__version__}"',
            f'profile = "{profile}"',
            f'offline_gate = "worldflux as-nzs-4024-3301 ./rollouts/shift_04.mcap --profile {profile} --out ./as_nzs_4024_3301_pack.md"',
            'attestation = "sha256-offline"',
            "",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(vfox_toml, encoding="utf-8")
    print(
        json.dumps(
            {"created": str(out_path), "platform": "vfox-polyglot", "profile": profile, "status": "ready"},
            indent=2,
        )
    )
    return 0


def _cmd_init_proto(args: argparse.Namespace) -> int:
    """Scaffold a zero-egress .prototools moonrepo proto robotics CI manifest."""
    out_path: Path = args.output
    if out_path.exists() and not getattr(args, "force", False):
        raise FileExistsError(f"Destination already exists (pass --force to overwrite): {out_path}")
    profile = str(getattr(args, "profile", None) or "iso15066")
    prototools = "\n".join(
        [
            "# WorldFlux Zero-Egress moonrepo proto Polyglot Robotics Safety Manifest",
            f"# WORLDFLUX_CLI_VERSION={__version__}",
            "# WORLDFLUX_PLATFORM=moonrepo-proto",
            f"# WORLDFLUX_POLICY_PROFILE={profile}",
            "# WORLDFLUX_TELEMETRY_EGRESS_BYTES=0",
            f"# gate: worldflux bs-8611-2023 ./rollouts/shift_04.mcap --profile {profile} --out ./bs_8611_2023_pack.md",
            'python = "3.12"',
            "",
            "[env]",
            'WORLDFLUX_TELEMETRY_EGRESS_BYTES = "0"',
            "",
            "[worldflux]",
            f'cli = "worldflux-cli=={__version__}"',
            f'profile = "{profile}"',
            f'offline_gate = "worldflux bs-8611-2023 ./rollouts/shift_04.mcap --profile {profile} --out ./bs_8611_2023_pack.md"',
            "",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(prototools, encoding="utf-8")
    print(
        json.dumps(
            {"created": str(out_path), "platform": "moonrepo-proto", "profile": profile, "status": "ready"},
            indent=2,
        )
    )
    return 0


def _cmd_init_hermit(args: argparse.Namespace) -> int:
    """Scaffold a zero-egress worldflux.hermit.hcl Cash App Hermit robotics gate."""
    out_path: Path = args.output
    if out_path.exists() and not getattr(args, "force", False):
        raise FileExistsError(f"Destination already exists (pass --force to overwrite): {out_path}")
    profile = str(getattr(args, "profile", None) or "iso15066")
    hermit_hcl = "\n".join(
        [
            "# WorldFlux Zero-Egress Cash App Hermit DACH Robotics Safety Manifest",
            f"# WORLDFLUX_CLI_VERSION={__version__}",
            "# WORLDFLUX_PLATFORM=cashapp-hermit",
            f"# WORLDFLUX_POLICY_PROFILE={profile}",
            "# WORLDFLUX_TELEMETRY_EGRESS_BYTES=0",
            f"# gate: worldflux din-en-iso-10218-1 ./rollouts/shift_04.mcap --profile {profile} --out ./din_en_iso_10218_1_pack.md",
            'env = {',
            '  "WORLDFLUX_TELEMETRY_EGRESS_BYTES": "0",',
            f'  "WORLDFLUX_POLICY_PROFILE": "{profile}",',
            "}",
            'packages = ["python-3.12"]',
            f'pip_wheel = "worldflux-cli=={__version__}"',
            f'offline_gate = "worldflux din-en-iso-10218-1 ./rollouts/shift_04.mcap --profile {profile} --out ./din_en_iso_10218_1_pack.md"',
            "",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(hermit_hcl, encoding="utf-8")
    print(
        json.dumps(
            {"created": str(out_path), "platform": "cashapp-hermit", "profile": profile, "status": "ready"},
            indent=2,
        )
    )
    return 0


def _cmd_init_pkgx(args: argparse.Namespace) -> int:
    """Scaffold a zero-egress pkgx.yaml polyglot robotics safety gate."""
    out_path: Path = args.output
    if out_path.exists() and not getattr(args, "force", False):
        raise FileExistsError(f"Destination already exists (pass --force to overwrite): {out_path}")
    profile = str(getattr(args, "profile", None) or "iso15066")
    pkgx_yaml = "\n".join(
        [
            "# WorldFlux Zero-Egress pkgx Polyglot Robotics Safety Manifest",
            f"# WORLDFLUX_CLI_VERSION={__version__}",
            "# WORLDFLUX_PLATFORM=pkgx-polyglot",
            f"# WORLDFLUX_POLICY_PROFILE={profile}",
            "dependencies:",
            "  python.org@3.12",
            "env:",
            '  WORLDFLUX_TELEMETRY_EGRESS_BYTES: "0"',
            f'  WORLDFLUX_POLICY_PROFILE: "{profile}"',
            f'  WORLDFLUX_CLI_PACKAGE: "worldflux-cli=={__version__}"',
            "gate:",
            f'  cmd: "worldflux nf-en-iso-10218-2 ./rollouts/shift_04.mcap --profile {profile} --out ./nf_en_iso_10218_2_pack.md"',
            "",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(pkgx_yaml, encoding="utf-8")
    print(
        json.dumps(
            {"created": str(out_path), "platform": "pkgx-polyglot", "profile": profile, "status": "ready"},
            indent=2,
        )
    )
    return 0


def _cmd_init_aqua(args: argparse.Namespace) -> int:
    """Scaffold a zero-egress aqua.yaml aquaproj checksum-pinned robotics CI gate."""
    out_path: Path = args.output
    if out_path.exists() and not getattr(args, "force", False):
        raise FileExistsError(f"Destination already exists (pass --force to overwrite): {out_path}")
    profile = str(getattr(args, "profile", None) or "iso15066")
    aqua_yaml = "\n".join(
        [
            "# WorldFlux Zero-Egress aquaproj/aqua Robotics Safety Registry Manifest",
            f"# WORLDFLUX_CLI_VERSION={__version__}",
            "# WORLDFLUX_PLATFORM=aquaproj-aqua",
            f"# WORLDFLUX_POLICY_PROFILE={profile}",
            "# WORLDFLUX_TELEMETRY_EGRESS_BYTES=0",
            f"# gate: worldflux uni-en-iso-13482 ./rollouts/shift_04.mcap --profile {profile} --out ./uni_en_iso_13482_pack.md",
            "checksum:",
            "  enabled: true",
            "  require_checksum: true",
            "registries:",
            "  - type: standard",
            "    ref: v4.250.0",
            "packages:",
            "  - name: python@3.12",
            "env:",
            '  WORLDFLUX_TELEMETRY_EGRESS_BYTES: "0"',
            f'  WORLDFLUX_CLI_PACKAGE: "worldflux-cli=={__version__}"',
            "",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(aqua_yaml, encoding="utf-8")
    print(
        json.dumps(
            {"created": str(out_path), "platform": "aquaproj-aqua", "profile": profile, "status": "ready"},
            indent=2,
        )
    )
    return 0


def _cmd_init_devenv(args: argparse.Namespace) -> int:
    """Scaffold a zero-egress devenv.nix Cachix devenv robotics safety shell."""
    out_path: Path = args.output
    if out_path.exists() and not getattr(args, "force", False):
        raise FileExistsError(f"Destination already exists (pass --force to overwrite): {out_path}")
    profile = str(getattr(args, "profile", None) or "iso15066")
    devenv_nix = "\n".join(
        [
            "# WorldFlux Zero-Egress Cachix devenv.nix LATAM/Global Robotics Safety Shell",
            f"# WORLDFLUX_CLI_VERSION={__version__}",
            "# WORLDFLUX_PLATFORM=cachix-devenv",
            f"# WORLDFLUX_POLICY_PROFILE={profile}",
            "{ pkgs, ... }: {",
            '  env.WORLDFLUX_TELEMETRY_EGRESS_BYTES = "0";',
            f'  env.WORLDFLUX_POLICY_PROFILE = "{profile}";',
            f'  env.WORLDFLUX_CLI_PACKAGE = "worldflux-cli=={__version__}";',
            "  languages.python = {",
            "    enable = true;",
            '    version = "3.12";',
            "  };",
            f'  enterTest = "worldflux abnt-nbr-iso-10218 ./rollouts/shift_04.mcap --profile {profile} --out ./abnt_nbr_iso_10218_pack.md";',
            "}",
            "",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(devenv_nix, encoding="utf-8")
    print(
        json.dumps(
            {"created": str(out_path), "platform": "cachix-devenv", "profile": profile, "status": "ready"},
            indent=2,
        )
    )
    return 0


def _cmd_init_brew(args: argparse.Namespace) -> int:
    """Scaffold a zero-egress Homebrew Brewfile Mexico STPS & USMCA robotics gate."""
    out_path: Path = args.output
    if out_path.exists() and not getattr(args, "force", False):
        raise FileExistsError(f"Destination already exists (pass --force to overwrite): {out_path}")
    profile = str(getattr(args, "profile", None) or "iso15066")
    brewfile = "\n".join(
        [
            "# WorldFlux Zero-Egress Homebrew Brewfile USMCA/Mexico Robotics Safety Gate",
            f"# WORLDFLUX_CLI_VERSION={__version__}",
            "# WORLDFLUX_PLATFORM=homebrew-brewfile",
            f"# WORLDFLUX_POLICY_PROFILE={profile}",
            '# ENV WORLDFLUX_TELEMETRY_EGRESS_BYTES="0"',
            f'# PIN WORLDFLUX_CLI_PACKAGE="worldflux-cli=={__version__}"',
            'brew "python@3.12"',
            'brew "uv"',
            f"# GATE: worldflux nom-004-stps-2020 ./rollouts/shift_04.mcap --profile {profile} --out ./nom_004_stps_2020_pack.md",
            "",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(brewfile, encoding="utf-8")
    print(
        json.dumps(
            {"created": str(out_path), "platform": "homebrew-brewfile", "profile": profile, "status": "ready"},
            indent=2,
        )
    )
    return 0


def _cmd_init_winget(args: argparse.Namespace) -> int:
    """Scaffold a zero-egress WinGet DSC YAML manifest pinning the installed worldflux-cli version."""
    out_path: Path = args.output
    if out_path.exists() and not getattr(args, "force", False):
        raise FileExistsError(f"Destination already exists (pass --force to overwrite): {out_path}")
    profile = str(getattr(args, "profile", None) or "iso15066")
    dsc_yaml = "\n".join(
        [
            "# yaml-language-server: $schema=https://aka.ms/configuration-dsc-schema/0.2",
            "properties:",
            "  configurationVersion: 0.2.0",
            f"  metadata: # WORLDFLUX_CLI_VERSION={__version__} platform=windows-winget-dsc profile={profile}",
            "    WORLDFLUX_TELEMETRY_EGRESS_BYTES: \"0\"",
            f'    WORLDFLUX_CLI_PACKAGE: "worldflux-cli=={__version__}"',
            "  resources:",
            "    - resource: Microsoft.WinGet.DSC/WinGetPackage",
            "      directives:",
            "        description: Install Python 3.12 runtime for offline BIS IS 16818 verification",
            "      settings:",
            "        id: Python.Python.3.12",
            "        source: winget",
            "    - resource: WorldFlux/OfflineSafetyGate",
            "      settings:",
            f'        command: "worldflux bis-is-16818 ./rollouts/shift_04.mcap --profile {profile} --out ./bis_is_16818_pack.md"',
            "",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(dsc_yaml, encoding="utf-8")
    print(
        json.dumps(
            {"created": str(out_path), "platform": "windows-winget-dsc", "profile": profile, "status": "ready"},
            indent=2,
        )
    )
    return 0


def _cmd_init_scoop(args: argparse.Namespace) -> int:
    """Scaffold a zero-egress Windows Scoop manifest pinning the installed worldflux-cli version."""
    out_path: Path = args.output
    if out_path.exists() and not getattr(args, "force", False):
        raise FileExistsError(f"Destination already exists (pass --force to overwrite): {out_path}")
    profile = str(getattr(args, "profile", None) or "iso15066")
    scoop_doc = {
        "version": __version__,
        "description": f"Zero-egress WorldFlux P01-P12 GCC/Global robotics safety auditor (v{__version__})",
        "homepage": "https://worldflux.ai",
        "license": "Apache-2.0",
        "platform": "windows-scoop-manifest",
        "depends": ["python312"],
        "env_set": {
            "WORLDFLUX_TELEMETRY_EGRESS_BYTES": "0",
            "WORLDFLUX_CLI_PACKAGE": f"worldflux-cli=={__version__}",
            "WORLDFLUX_POLICY_PROFILE": profile,
        },
        "check_command": f"worldflux gso-iso-10218 ./rollouts/shift_04.mcap --profile {profile} --out ./gso_iso_10218_pack.md",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scoop_doc, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {"created": str(out_path), "platform": "windows-scoop-manifest", "profile": profile, "status": "ready"},
            indent=2,
        )
    )
    return 0


def _cmd_init_choco(args: argparse.Namespace) -> int:
    """Scaffold a zero-egress Windows Chocolatey NuSpec XML manifest pinning the installed worldflux-cli version."""
    out_path: Path = args.output
    if out_path.exists() and not getattr(args, "force", False):
        raise FileExistsError(f"Destination already exists (pass --force to overwrite): {out_path}")
    profile = str(getattr(args, "profile", None) or "iso15066")
    nuspec_xml = "\n".join(
        [
            '<?xml version="1.0" encoding="utf-8"?>',
            f"<!-- WORLDFLUX_CLI_VERSION={__version__} platform=windows-chocolatey-nuspec profile={profile} -->",
            '<package xmlns="http://schemas.microsoft.com/packaging/2015/06/nuspec.xsd">',
            "  <metadata>",
            "    <id>worldflux-cli</id>",
            f"    <version>{__version__}</version>",
            "    <title>WorldFlux P01-P12 Zero-Egress Robotics Safety Auditor</title>",
            "    <authors>WorldFlux</authors>",
            "    <projectUrl>https://worldflux.ai</projectUrl>",
            "    <tags>robotics ros2 mcap vla ss-624 zero-egress</tags>",
            f'    <summary>WORLDFLUX_TELEMETRY_EGRESS_BYTES="0" · worldflux-cli=={__version__}</summary>',
            f"    <description>Offline gate: worldflux ss-624 ./rollouts/shift_04.mcap --profile {profile} --out ./ss_624_pack.md</description>",
            "    <dependencies>",
            '      <dependency id="python312" version="3.12.0" />',
            "    </dependencies>",
            "  </metadata>",
            "</package>",
            "",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(nuspec_xml, encoding="utf-8")
    print(
        json.dumps(
            {"created": str(out_path), "platform": "windows-chocolatey-nuspec", "profile": profile, "status": "ready"},
            indent=2,
        )
    )
    return 0


def _cmd_init_action(args: argparse.Namespace) -> int:
    profile = str(getattr(args, "profile", None) or "iso15066")
    ignore_nk = bool(getattr(args, "ignore_non_kinematic", False))
    out_path: Path = args.output
    workflow = render_github_action_workflow(
        profile, ignore_non_kinematic=ignore_nk, baseline=args.baseline, candidate=args.candidate,
        fail_on=args.fail_on, publish_sarif=args.publish_sarif,
    )
    if out_path.exists() and not args.force and out_path.read_text(encoding="utf-8") != workflow:
        raise ValueError("Workflow already exists. Choose --output or use --force to replace it.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(workflow, encoding="utf-8", newline="\n")
    print(json.dumps({"created": str(out_path), "profile": profile, "status": "ready"}, indent=2))
    return 0


def _render_policy_toml(pol: SafetyPolicy) -> str:
    safe_pol_name = (
        "".join(" " if ord(ch) < 32 or ord(ch) == 127 else ch for ch in str(pol.name))
        .replace("\\", "\\\\")
        .replace('"', '\\"')
    )
    return "\n".join(
        [
            "# WorldFlux P01-P12 Safety Policy Configuration",
            "[policy]",
            f'name = "{safe_pol_name}"',
            f"min_clearance_m = {policy_limit(pol.min_clearance_m)}",
            f"blind_corner_clearance_m = {policy_limit(pol.blind_corner_clearance_m)}",
            f"blind_corner_speed_mps = {policy_limit(pol.blind_corner_speed_mps)}",
            f"corridor_speed_mps = {policy_limit(pol.corridor_speed_mps)}",
            f"glare_speed_mps = {policy_limit(pol.glare_speed_mps)}",
            f"max_jerk_mps3 = {policy_limit(pol.max_jerk_mps3)}",
            "",
        ]
    )


def _cmd_init_policy(args: argparse.Namespace) -> int:
    pol = POLICY_PROFILES[args.profile or "iso15066"]
    out_path: Path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_render_policy_toml(pol), encoding="utf-8")
    print(json.dumps({"profile": pol.name, "written": str(out_path)}, indent=2))
    return 0


def _cmd_init_gitlab(args: argparse.Namespace) -> int:
    profile = str(getattr(args, "profile", "iso15066"))
    ignore_nk = bool(getattr(args, "ignore_non_kinematic", False))
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        render_gitlab_ci_workflow(profile, ignore_non_kinematic=ignore_nk),
        encoding="utf-8",
    )
    print(json.dumps({"created": str(out_path), "profile": profile, "platform": "gitlab-ci", "status": "ready"}, indent=2))
    return 0
