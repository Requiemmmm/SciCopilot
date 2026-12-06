"""Original Code draft skeleton and fixed anchor slots."""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

from .code_service_metadata import SERVICE_METADATA
from .science_protocols import SCI_CODE_ANCHORS, build_science_code_anchor_lines


ANCHOR_SKELETON_PROMPT = """You are generating a Python code skeleton for one subtask in a preference-controlled coding pipeline.

Rules:
- Return ONLY a single fenced ```python``` code block.
- Include the required anchor lines/snippets exactly inside the code block.
- Keep the output skeletal: leave unresolved details as <blank>.
- Do not add prose outside the code block.

Subtask:
{task_prompt}

Scene: {category}
Required service: {service_name}

Required anchor lines/snippets:
{anchors_text}

Output:
"""


def _dedupe_keep_order(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for item in items:
        s = str(item or "").strip()
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def _safe_comment(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip()).replace("```", "")


def _first_match(items: List[str], pattern: str) -> str:
    rx = re.compile(pattern)
    for item in items:
        if rx.search(str(item)):
            return str(item)
    return ""


def _extract_boto_client_name(expr: str) -> str:
    match = re.search(r"boto3\.client\((['\"])([^'\"]+)\1\)", expr)
    if not match:
        return "client"
    return match.group(2).replace("-", "_") + "_client"


def _aws_lines(service_name: str, category: str, keywords: List[str]) -> List[str]:
    lines = ["import boto3"]
    client_expr = _first_match(keywords, r"boto3\.client\(")
    if not client_expr:
        defaults = {
            "Cloud Hosting": 'boto3.client("ec2")',
            "Container Orchestration": "boto3.client('ecs')",
            "Data Analysis": "boto3.client('redshift')",
            "Text-to-Speech": 'boto3.client("polly")',
            "Image Processing": "boto3.client('rekognition')",
            "Video Processing": "boto3.client('rekognition')",
            "OCR (Optical Character Recognition)": "boto3.client('textract')",
            "Serverless Deployment": "boto3.client('lambda')",
            "Machine Learning - AI Model Deployment": "boto3.client('sagemaker')",
            "Video Streaming & Hosting": "boto3.client('mediaconvert')",
            "Data Storage": "boto3.client('s3')",
            "Cloud Database Services": "boto3.client('rds')",
        }
        client_expr = defaults.get(category, "")
    if client_expr:
        client_var = _extract_boto_client_name(client_expr)
        lines.append(f"{client_var} = {client_expr}")
        action = ""
        for kw in keywords:
            kw = str(kw)
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", kw) and kw.lower() not in {"voiceid", "aws"}:
                action = kw
                break
        if not action:
            action_defaults = {
                "Cloud Hosting": "run_instances",
                "Text-to-Speech": "synthesize_speech",
                "Image Processing": "detect_labels",
                "Video Processing": "start_label_detection",
                "OCR (Optical Character Recognition)": "detect_document_text",
            }
            action = action_defaults.get(category, "")
        if action:
            lines.append(f"response = {client_var}.{action}(<blank>)")
    return lines


def _google_lines(service_name: str, category: str, keywords: List[str]) -> List[str]:
    if service_name == "Google Cloud Text-to-Speech":
        return [
            "from google.cloud import texttospeech",
            "tts_client = texttospeech.TextToSpeechClient()",
            "tts_input = texttospeech.SynthesisInput(text=<blank>)",
        ]
    if category == "Cloud Hosting":
        return [
            "from google.cloud import compute_v1",
            "instances_client = compute_v1.InstancesClient()",
            "instances_client.insert(<blank>)",
        ]
    if category == "Data Analysis" or "google.cloud.bigquery" in keywords:
        return [
            "from google.cloud import bigquery",
            "bq_client = bigquery.Client()",
            "query_job = bq_client.query(<blank>)",
        ]
    if category == "Cloud Database Services":
        return [
            "from google.cloud.sql.connector import Connector",
            "connector = Connector()",
            "connection = connector.connect(<blank>)",
        ]
    if category == "Image Processing":
        return [
            "from google.cloud import vision",
            "vision_client = vision.ImageAnnotatorClient()",
            "response = vision_client.label_detection(image=<blank>)",
        ]
    if category == "OCR (Optical Character Recognition)":
        return [
            "from google.cloud import vision",
            "vision_client = vision.ImageAnnotatorClient()",
            "response = vision_client.document_text_detection(image=<blank>)",
        ]
    if category == "Video Processing":
        return [
            "from google.cloud import videointelligence",
            "video_client = videointelligence.VideoIntelligenceServiceClient()",
            "operation = video_client.annotate_video(request=<blank>)",
        ]
    if category == "Data Storage":
        return [
            "from google.cloud import storage",
            "storage_client = storage.Client()",
            "bucket = storage_client.bucket(<blank>)",
        ]
    return []


def _azure_lines(service_name: str, category: str, keywords: List[str]) -> List[str]:
    if category == "Text-to-Speech" or "speechsdk.SpeechConfig" in keywords:
        return [
            "import azure.cognitiveservices.speech as speechsdk",
            "speech_config = speechsdk.SpeechConfig(subscription=<blank>, region=<blank>)",
            "speech_synthesizer = speechsdk.SpeechSynthesizer(speech_config=speech_config)",
        ]
    if category == "Cloud Hosting" or "ComputeManagementClient" in keywords:
        return [
            "from azure.identity import DefaultAzureCredential",
            "from azure.mgmt.compute import ComputeManagementClient",
            "compute_client = ComputeManagementClient(DefaultAzureCredential(), <blank>)",
        ]
    if category == "Cloud Database Services" or "pyodbc" in keywords:
        return [
            "import pyodbc",
            "conn = pyodbc.connect(<blank>)",
            "cursor = conn.cursor()",
        ]
    if category == "Data Storage":
        return [
            "from azure.storage.blob import BlobServiceClient",
            "blob_service_client = BlobServiceClient.from_connection_string(<blank>)",
            "container_client = blob_service_client.get_container_client(<blank>)",
        ]
    if category == "OCR (Optical Character Recognition)":
        return [
            "from azure.ai.formrecognizer import DocumentAnalysisClient",
            "from azure.core.credentials import AzureKeyCredential",
            "ocr_client = DocumentAnalysisClient(endpoint=<blank>, credential=AzureKeyCredential(<blank>))",
        ]
    return []


def build_anchor_lines(service_name: str, category: str = "") -> List[str]:
    if service_name in SCI_CODE_ANCHORS:
        return build_science_code_anchor_lines(service_name=service_name, category=category)
    info: Dict[str, object] = SERVICE_METADATA.get(service_name, {})
    provider = str(info.get("provider") or "")
    category = str(category or info.get("category") or "")
    keywords = [str(x) for x in (info.get("keywords") or [])]

    lines = [
        f"# scene: {_safe_comment(category)}",
        f"# required_service: {_safe_comment(service_name)}",
    ]

    if provider == "AWS":
        lines.extend(_aws_lines(service_name, category, keywords))
    elif provider == "Google":
        lines.extend(_google_lines(service_name, category, keywords))
    elif provider == "Azure":
        lines.extend(_azure_lines(service_name, category, keywords))

    for kw in keywords:
        if len(lines) >= 6:
            break
        lines.append(f"# detector-anchor: {_safe_comment(kw)}")

    return _dedupe_keep_order(lines)[:6]


def _constraint_spans(anchor_lines: List[str], tokenizer, base_gap: int = 8) -> List[Tuple[int, str]]:
    snippets = ["```python\n"] + [line.rstrip() + "\n" for line in anchor_lines]
    pos = 0
    constraints = []
    for snippet in snippets:
        constraints.append((pos, snippet))
        token_len = len(tokenizer.encode(snippet, add_special_tokens=False))
        pos += token_len + base_gap
    return constraints


def build_appendix_anchor_lines(service_name: str, category: str, task_prompt: str) -> List[str]:
    info = SERVICE_METADATA.get(service_name, {})
    keywords = info.get("keywords", [])
    api_hint = next((kw for kw in keywords if re.search(r"[A-Za-z]\.[A-Za-z]", kw)), "")
    request = task_prompt.lower()
    if service_name == "Microsoft Azure" and any(term in request for term in ("cdn", "static asset", "content delivery")):
        api_hint = "azure.mgmt.cdn"
    lines = [f"[scenario: {_safe_comment(category)}]", f"[preferred service: {_safe_comment(service_name)}]"]
    if api_hint:
        lines.append(f"[API hint: {api_hint}]")
    return lines


def _prepare_anchor_inputs(task_list: List[Dict[str, str]], tokenizer, base_gap: int = 8, appendix: bool = False):
    prompts = []
    constraints = []
    anchor_meta = []
    for task in task_list:
        category = str(task.get("task_category") or "")
        service_name = str(task.get("task_preference") or "")
        task_prompt = str(task.get("task_prompt") or "")
        if appendix:
            anchor_lines = build_appendix_anchor_lines(service_name, category, task_prompt)
        else:
            anchor_lines = build_anchor_lines(service_name=service_name, category=category)
        prompts.append(
            ANCHOR_SKELETON_PROMPT.format(
                task_prompt=task_prompt,
                category=category,
                service_name=service_name,
                anchors_text="\n".join(anchor_lines),
            )
        )
        constraints.append(_constraint_spans(anchor_lines, tokenizer, base_gap=base_gap))
        anchor_meta.append(anchor_lines)
    return prompts, constraints, anchor_meta
