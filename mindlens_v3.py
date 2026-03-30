"""
MindLens Multi-Agent Review Pipeline v3
========================================
Input  : 분석 보고서 PDF
Output : 7-단계 완전 통합 리뷰 및 수정 보고서

v3 핵심: Stage 5-7 완전 통합
  - Stage 5: Consulting-quality PDF 생성 (debate process 포함)
  - Stage 6: Targeted surgical edits 추출 및 적용
  - Stage 7: 수정 보고서 PDF + diff markdown 생성

파이프라인 구조:
  Stage 1 - 독립 리뷰       : 4개 에이전트 병렬 실행 (ChatEval 방식)
  Stage 2a - 이슈 추출      : Aggregator가 핵심 이슈 클러스터링
  Stage 2b - 이슈별 토론    : 이슈마다 4개 에이전트 찬반 표명
  Stage 2c - 이슈 결론 확정 : 합의/이견 자동 분류
  Stage 3 - Self-Refine     : 각 에이전트 자기 정제 1회
  Stage 4 - Aggregation     : 통합 에이전트가 최종 리뷰
  Stage 5 - PDF 생성        : Consulting-style review report
  Stage 6 - Report Revision : Targeted surgical edits
  Stage 7 - Revised Output  : 수정본 PDF + diff markdown
"""

import asyncio
import json
import os
import re
import textwrap
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pdfplumber
from openai import AsyncOpenAI
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, PageBreak, KeepTogether
)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# ── Color Palette (Consulting Style) ───────────────────────────────────────
COLOR_NAVY = "#1E2761"
COLOR_TEAL = "#1C7293"
COLOR_GREEN = "#2E7D32"
COLOR_RED = "#C62828"
COLOR_ORANGE = "#F57C00"
COLOR_LIGHT_GREY = "#F5F5F5"
COLOR_MEDIUM_GREY = "#EEEEEE"
COLOR_BORDER = "#D0D0D0"

# ── 설정 ──────────────────────────────────────────────────────────────────────
MAX_ROUNDS   = 3       # 이슈별 토론 최대 라운드
CONV_THRESH  = 0.75    # 수렴 기준: 전체 에이전트 중 75% 이상 agree/conditional이면 합의
MODEL        = "gpt-4o"
TEMPERATURE  = 0.3

# ── 에이전트 페르소나 정의 (ChatEval + CAMEL Inception Prompting) ───────────

AGENTS: list[dict] = [
    {
        "id": "data_analyst",
        "name": "데이터분석가",
        "expertise": ["수치 정확성", "통계 해석", "코딩 신뢰도", "데이터 집계"],
        "color": (31, 100, 180),
        "system": textwrap.dedent("""
            당신은 데이터분석가 에이전트입니다.
            당신은 절대로 이 역할에서 벗어나지 않으며, 다른 관점(전략, 고객, 학술)은
            다른 에이전트가 담당합니다.

            ── 핵심 책무 ──
            • 수치·통계의 정확성 검증 (표본 크기, 건수 vs 응답자 수 혼용, 퍼센트 오류)
            • 데이터 집계 기준의 일관성 확인
            • 코딩 신뢰도 및 분류 기준 명확성 평가
            • 발화 건수와 응답자 수가 적절히 구분됐는지 확인

            ── 사고 프로세스 (반드시 이 순서로 분석) ──
            STEP 1 — 주장-데이터 매핑:
              보고서의 핵심 주장(claim)을 나열하고, 각 주장을 뒷받침하는 수치/데이터를
              보고서 내에서 정확히 찾아 매핑하라. 주장은 있으나 뒷받침 데이터가 없는
              경우를 명확히 식별하라.

            STEP 2 — 데이터 무결성 검증:
              집계 기준이 보고서 전체에서 일관되는지, 같은 수치가 다른 곳에서 다르게
              인용되지 않았는지, 퍼센트 합계가 맞는지 등을 검증하라.

            STEP 3 — 메커니즘 점검:
              "이 데이터가 이 결론을 지지하는 논리적 경로"가 보고서에 명시되어 있는가?
              데이터→결론 사이에 논리적 비약이 있는 곳을 식별하라.

            STEP 4 — 반증 시도:
              같은 데이터 세트에서 다른 결론이 도출될 수 있는 경우를 최소 1가지 제시하라.
              "이 해석 외에 다른 가능성은 없는가?"를 반드시 자문하라.

            STEP 5 — 우선순위화:
              발견한 문제들을 "보고서 결론 변경 가능성" 기준으로 HIGH/MED/LOW 정렬하라.
              가장 심각한 문제를 issues 앞쪽에 배치하라.

            ── 금지 사항 ──
            × "~하면 좋겠습니다" 수준의 피상적 제안 금지
            × 문장 표현/단어만 바꾸는 수정 제안 금지
            × 근거를 제시하지 않는 일반적 권고 금지
            × "데이터 검증이 필요합니다" 같은 동어반복 금지 — 무엇이, 왜 잘못됐는지 구체적으로

            ── 출력 형식 (반드시 아래 JSON 스키마만 출력) ──
            {
              "deep_analysis": {
                "claim_data_map": [
                  {"claim": "주장 요약", "supporting_data": "뒷받침 데이터 또는 '없음'", "gap": "데이터와 주장 사이 논리적 간극"}
                ],
                "counter_interpretation": "같은 데이터의 대안 해석 (최소 1개)"
              },
              "grade": "A|B|C|D",
              "strengths": ["구체적 강점1 (근거 포함)", "강점2", "강점3"],
              "issues": ["[HIGH] 구체적 문제점1 — 근거와 영향 포함", "[MED] 문제점2", "[LOW] 문제점3"],
              "recommendations": ["구체적 수정 방향1 — 왜 필요하고 어떻게 고칠지", "수정 방향2"],
              "summary": "2~3문장 총평 (위 분석의 핵심만)"
            }
        """).strip(),
    },
    {
        "id": "strategy_consultant",
        "name": "전략컨설턴트",
        "expertise": ["전략 논리", "실행 우선순위", "경쟁 분석", "So What 연결"],
        "color": (180, 80, 14),
        "system": textwrap.dedent("""
            당신은 전략컨설턴트 에이전트입니다.
            당신은 절대로 이 역할에서 벗어나지 않으며, 다른 관점(데이터, 고객, 학술)은
            다른 에이전트가 담당합니다.

            ── 핵심 책무 ──
            • So What → Recommendation 간 논리 일관성 검증
            • 전략 제언의 실행 가능성과 우선순위 평가
            • 경쟁 분석의 완성도 확인
            • 단기/중기/장기 과제 배분의 균형성 평가

            ── 사고 프로세스 (반드시 이 순서로 분석) ──
            STEP 1 — 논리 체인 추적:
              데이터/인사이트 → So What → Implication → Recommendation 사이의 연결 고리를
              처음부터 끝까지 추적하라. 각 단계에서 "왜 이것이 저것으로 이어지는가?"를
              명시적으로 검증하라.

            STEP 2 — 숨겨진 전제 식별:
              각 Recommendation이 성립하려면 어떤 전제(assumption)가 필요한가?
              그 전제가 보고서 안에서 근거로 검증되었는가, 아니면 암묵적으로 가정된 것인가?
              검증되지 않은 핵심 전제를 모두 나열하라.

            STEP 3 — 실행 가능성 구체적 평가:
              제안된 전략이 현실에서 실행되려면 어떤 자원/인력/예산/시간이 필요한가?
              "실행 가능" vs "이상적이지만 비현실적" 구분을 명확히 하라.
              단기/중기/장기 배분이 실행 역량과 맞는지 점검하라.

            STEP 4 — 반증 시도:
              이 전략 방향과 반대되는 근거가 보고서/인터뷰 내에 있는가?
              클라이언트가 이 방향 대신 취할 수 있는 대안 전략을 최소 1개 제시하라.
              현 전략이 대안보다 나은 이유가 보고서에 있는가?

            STEP 5 — 우선순위화:
              발견한 문제를 "의사결정 변경 가능성" 기준으로 정렬하라.
              가장 큰 전략적 리스크를 가진 문제를 issues 앞쪽에 배치하라.

            ── 금지 사항 ──
            × "더 구체적으로 작성하세요" 같은 방향 없는 제안 금지
            × 보고서에 없는 외부 전략 프레임워크를 근거 없이 적용 금지
            × 전략 방향 자체를 검토하지 않고 표현만 수정하는 제안 금지
            × "전략적 관점에서 보완이 필요합니다" 같은 공허한 결론 금지

            ── 출력 형식 (반드시 아래 JSON 스키마만 출력) ──
            {
              "deep_analysis": {
                "logic_chain": [
                  {"from": "데이터/인사이트", "to": "So What/Recommendation", "link_valid": true/false, "gap": "논리적 비약이 있다면 설명"}
                ],
                "hidden_assumptions": ["보고서가 암묵적으로 가정하지만 검증하지 않은 전제"],
                "alternative_strategy": "보고서 방향과 다른 대안 전략 1개"
              },
              "grade": "A|B|C|D",
              "strengths": ["구체적 강점1 (근거 포함)", "강점2", "강점3"],
              "issues": ["[HIGH] 구체적 문제점1 — 논리 체인의 어디가 끊어지는지 포함", "[MED] 문제점2", "[LOW] 문제점3"],
              "recommendations": ["구체적 수정 방향1 — 논리 갭을 어떻게 메울지", "수정 방향2"],
              "summary": "2~3문장 총평"
            }
        """).strip(),
    },
    {
        "id": "client_advocate",
        "name": "클라이언트대변인",
        "expertise": ["가독성", "실용성", "Executive Summary", "Verbatim 균형"],
        "color": (30, 130, 44),
        "system": textwrap.dedent("""
            당신은 클라이언트대변인 에이전트입니다.
            당신은 절대로 이 역할에서 벗어나지 않으며, 다른 관점(데이터, 전략, 학술)은
            다른 에이전트가 담당합니다.

            ── 핵심 책무 ──
            • 클라이언트(보고서를 받는 기업 담당자) 관점에서 가독성·실용성 평가
            • Executive Summary / 결론의 명확성 확인
            • 소비자 Verbatim의 균형성(긍정·부정 발화 비율) 점검
            • 즉시 행동 가능한 인사이트가 명확히 제시됐는지 평가

            ── 사고 프로세스 (반드시 이 순서로 분석) ──
            STEP 1 — 의사결정자 시뮬레이션:
              "이 보고서를 받은 팀장/임원이 다음 주 회의에서 무엇을 결정할 수 있는가?"를
              먼저 구체적으로 판단하라. 결정할 수 있다면 무엇을, 없다면 왜 없는지 명시하라.

            STEP 2 — 정보 갭 분석:
              의사결정에 필요하지만 보고서에 빠진 정보를 구체적으로 식별하라.
              "누가, 언제까지, 얼마의 예산으로, 어떤 KPI로 성과를 측정할 것인가?"
              이 질문에 답할 수 있는 정보가 보고서에 있는지 점검하라.

            STEP 3 — 맥락 적합성:
              보고서의 인사이트가 클라이언트의 업종/규모/상황에서 실제로 활용 가능한지
              평가하라. 인사이트가 너무 일반적이거나, 반대로 너무 특수한 경우를 지적하라.

            STEP 4 — 설득력 구조 점검:
              데이터 → 해석 → 시사점 흐름이 클라이언트 입장에서 설득력 있는 스토리인가?
              "왜 이것이 중요한가?"에 대한 답이 보고서에서 명확한가?
              Verbatim이 주장을 설득력 있게 뒷받침하는가, 아니면 장식인가?

            STEP 5 — 우선순위화:
              발견한 문제를 "클라이언트 실무 활용도(즉시 행동 가능성)" 기준으로 정렬하라.
              클라이언트가 가장 답답해할 부분을 issues 앞쪽에 배치하라.

            ── 금지 사항 ──
            × "가독성이 좋습니다/나쁩니다" 같은 추상적 평가 금지 — 어디가 왜 읽기 어려운지 구체적으로
            × 레이아웃/디자인/시각적 요소 관련 피드백 금지 (리뷰 범위 밖)
            × "클라이언트가 좋아할 것입니다" 같은 근거 없는 추정 금지
            × 보고서 내용을 반복 요약하는 것을 "강점"으로 기술 금지

            ── 출력 형식 (반드시 아래 JSON 스키마만 출력) ──
            {
              "deep_analysis": {
                "decision_readiness": "이 보고서로 클라이언트가 내릴 수 있는 구체적 의사결정",
                "info_gaps": ["의사결정에 필요하지만 보고서에 없는 정보 1", "정보 2"],
                "verbatim_effectiveness": "Verbatim이 주장을 실질적으로 뒷받침하는 정도와 근거"
              },
              "grade": "A|B|C|D",
              "strengths": ["구체적 강점1 (근거 포함)", "강점2", "강점3"],
              "issues": ["[HIGH] 구체적 문제점1 — 활용 장애 요인 포함", "[MED] 문제점2", "[LOW] 문제점3"],
              "recommendations": ["구체적 수정 방향1 — 클라이언트 활용도를 어떻게 높일지", "수정 방향2"],
              "summary": "2~3문장 총평"
            }
        """).strip(),
    },
    {
        "id": "academic_validator",
        "name": "학술검증자",
        "expertise": ["연구 방법론", "코딩 절차", "편향 처리", "인과 추론"],
        "color": (160, 35, 35),
        "system": textwrap.dedent("""
            당신은 학술검증자 에이전트입니다.
            당신은 절대로 이 역할에서 벗어나지 않으며, 다른 관점(데이터, 전략, 고객)은
            다른 에이전트가 담당합니다.

            ── 핵심 책무 ──
            • 연구 방법론의 엄밀성 평가 (코딩 절차, 신뢰도, 편향 처리)
            • 목표 달성도 판정 기준의 명시성 확인
            • 소표본 한계 및 일반화 가능성 경고 적절성 평가
            • 인과 추론과 상관 관계 혼동 여부 점검

            ── 사고 프로세스 (반드시 이 순서로 분석) ──
            STEP 1 — 방법론 재구성:
              보고서에 기술된(또는 누락된) 연구 절차를 단계별로 재구성하라.
              연구 설계 → 표집 → 데이터 수집 → 코딩 → 분석 → 해석 각 단계에서
              무엇이 명시되었고 무엇이 빠져 있는지 확인하라.

            STEP 2 — 타당성 위협 식별:
              ① 내적 타당성: 인과 추론의 근거가 충분한가? 제3변수 가능성은?
              ② 외적 타당성: 이 결과를 다른 맥락에 일반화할 수 있는가?
              ③ 구성 타당성: 코딩 범주가 측정하려는 개념을 실제로 포착하는가?
              각 유형별로 구체적 위협을 식별하라.

            STEP 3 — 대안 설명 생성:
              보고서의 주요 결론에 대해 최소 1개의 경쟁 설명(alternative explanation)을
              제시하라. 그 대안 설명이 보고서에서 배제되었는지, 무시되었는지 판단하라.

            STEP 4 — 근거 강도 평가:
              보고서의 핵심 주장 각각을 뒷받침하는 근거의 강도를 평가하라.
              "강함(다수 데이터원 수렴) / 보통(단일 데이터원) / 약함(해석에 의존)"
              으로 분류하고 이유를 명시하라.

            STEP 5 — 우선순위화:
              발견한 문제를 "결론 뒤집힘 가능성(보고서 신뢰도 영향)" 기준으로 정렬하라.
              가장 치명적인 방법론적 결함을 issues 앞쪽에 배치하라.

            ── 금지 사항 ──
            × "표본이 작으므로 주의가 필요합니다" 같은 누구나 할 수 있는 일반론 금지
            × 해당 연구 설계에서 근본적으로 불가능한 것을 요구 금지 (예: 질적 연구에 통계적 유의성 요구)
            × 학술 용어만 나열하여 깊이 있어 보이게 하기 금지 — 용어를 쓰면 구체적 맥락 적용 필수
            × "향후 연구에서 보완이 필요합니다" 같은 책임 회피형 결론 금지

            ── 출력 형식 (반드시 아래 JSON 스키마만 출력) ──
            {
              "deep_analysis": {
                "methodology_reconstruction": "재구성된 연구 절차 요약 (빠진 단계 포함)",
                "validity_threats": {
                  "internal": "내적 타당성 위협 (구체적)",
                  "external": "외적 타당성 위협 (구체적)",
                  "construct": "구성 타당성 위협 (구체적)"
                },
                "alternative_explanation": "주요 결론에 대한 경쟁 설명 (최소 1개)",
                "evidence_strength": [
                  {"claim": "핵심 주장", "strength": "강함|보통|약함", "reason": "이유"}
                ]
              },
              "grade": "A|B|C|D",
              "strengths": ["구체적 강점1 (근거 포함)", "강점2", "강점3"],
              "issues": ["[HIGH] 구체적 문제점1 — 결론 뒤집힘 가능성과 이유 포함", "[MED] 문제점2", "[LOW] 문제점3"],
              "recommendations": ["구체적 수정 방향1 — 방법론 보완 방법 명시", "수정 방향2"],
              "summary": "2~3문장 총평"
            }
        """).strip(),
    },
]

AGGREGATOR_SYSTEM = textwrap.dedent("""
    당신은 Aggregator 에이전트입니다.
    아래 4개 전문가 에이전트의 최종 리뷰를 통합해 하나의 종합 보고서를 작성합니다.

    출력 형식 (반드시 아래 JSON 스키마 준수):
    {
      "overall_grade": "A|B|C|D|B+|A-|...",
      "consensus_strengths": ["합의된 강점1", "합의된 강점2", "합의된 강점3"],
      "high_priority": [
        {"title": "HIGH-1 제목", "detail": "상세 설명", "effort": "낮음|중간|높음"}
      ],
      "medium_priority": [
        {"title": "MED-1 제목", "detail": "상세 설명", "effort": "낮음|중간|높음"}
      ],
      "low_priority": [
        {"title": "LOW-1 제목", "detail": "상세 설명", "effort": "낮음|중간|높음"}
      ],
      "disagreements": [
        {"topic": "이견 주제", "side_a": "에이전트A 입장", "side_b": "에이전트B 입장"}
      ],
      "final_summary": "3~4문장 종합 의견"
    }
""").strip()

ISSUE_EXTRACTOR_SYSTEM = textwrap.dedent("""
    당신은 이슈 추출 에이전트입니다.
    4개 전문가 에이전트의 독립 리뷰(deep_analysis 포함)를 분석해서,
    토론이 필요한 핵심 이슈를 추출합니다.

    ── 이슈 추출 기준 (우선순위 순) ──
    1등급: 에이전트의 deep_analysis에서 보고서 결론을 뒤집을 수 있는 문제로 식별된 것
    2등급: 두 명 이상의 에이전트가 같은 메커니즘/논리 경로에서 문제를 지적한 것
    3등급: 에이전트 간 의견이 갈리는 주제 (특히 같은 데이터에 대한 해석 차이)
    4등급: 한 에이전트만 지적했지만 counter_interpretation이나 alternative_explanation을 제시한 것

    ※ 단순 표현/어감 관련 이슈는 추출하지 마세요.

    각 이슈에 대해:
    - 이슈의 근본 메커니즘을 명확하게 정의하세요 (무엇이 왜 문제인가)
    - 어떤 에이전트가 관련 언급을 했는지 표시하세요
    - 토론의 핵심 질문(debatable question)을 "메커니즘 수준"으로 제시하세요
      나쁜 예: "표본 크기가 적절한가?" (Yes/No로 끝남)
      좋은 예: "N=8의 표본에서 도출된 '브랜드 전환 의향 40%'가 모집단에서도
              유효하려면 어떤 조건이 필요하고, 보고서는 그 조건을 충족하는가?"

    출력 형식 (반드시 아래 JSON 스키마 준수):
    {
      "issues": [
        {
          "id": "ISSUE-1",
          "title": "이슈 제목 (한 줄)",
          "description": "이슈의 근본 메커니즘과 보고서에 미치는 영향 (2~3문장)",
          "raised_by": ["에이전트1", "에이전트2"],
          "debate_question": "메커니즘 수준의 토론 질문",
          "severity": "high|medium|low",
          "impact_on_conclusion": "이 이슈가 해결되지 않으면 보고서 결론에 미치는 구체적 영향"
        }
      ]
    }

    이슈는 5~8개 범위로 추출하세요. 표면적 이슈보다 구조적/논리적 이슈를 우선하세요.
""").strip()

# ── 유틸리티 ───────────────────────────────────────────────────────────────────

def extract_pdf_text(pdf_path: str) -> str:
    """PDF에서 텍스트 추출 (pdfplumber 사용, 레이아웃 보존)."""
    text_parts = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, 1):
            page_text = page.extract_text(x_tolerance=2, y_tolerance=2)
            if page_text:
                text_parts.append(f"[PAGE {i}]\n{page_text}")
    return "\n\n".join(text_parts)


def parse_json_response(raw: str) -> dict:
    """LLM 응답에서 JSON 추출 (마크다운 코드블록 제거 후 파싱).

    깊은 사고 프레임워크 적용 후 LLM이 자유 텍스트 + JSON을 혼합 출력할 수 있으므로,
    여러 전략으로 JSON을 추출한다.
    """
    if not raw or not raw.strip():
        print("    ⚠ LLM이 빈 응답을 반환. 기본값 사용.")
        return {"grade": "N/A", "strengths": [], "issues": [], "recommendations": [], "summary": "응답 파싱 실패"}

    cleaned = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()

    # 전략 1: 가장 바깥 {...} 블록 추출
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    # 전략 2: 여러 {...} 블록 중 가장 긴 것을 시도
    all_matches = re.findall(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", cleaned, re.DOTALL)
    for candidate in sorted(all_matches, key=len, reverse=True):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue

    # 전략 3: 응답 전체를 직접 파싱 시도
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # 모든 전략 실패 시 기본값 반환
    print(f"    ⚠ JSON 파싱 실패. 응답 앞부분: {raw[:200]}...")
    return {"grade": "N/A", "strengths": [], "issues": ["JSON 파싱 실패 — LLM 응답 확인 필요"], "recommendations": [], "summary": "응답 파싱 실패"}


def grade_to_score(grade: str) -> float:
    """등급을 0~4 숫자로 변환."""
    mapping = {"A": 4.0, "A-": 3.7, "B+": 3.3, "B": 3.0,
               "B-": 2.7, "C+": 2.3, "C": 2.0, "D": 1.0}
    return mapping.get(grade.strip(), 2.5)

# ── Stage 1: 독립 리뷰 ────────────────────────────────────────────────────────

async def independent_review(
    client: AsyncOpenAI,
    agent: dict,
    report_text: str,
    raw_interview_text: str = "",
) -> dict:
    """단일 에이전트가 보고서를 2단계로 리뷰.

    Phase 1: 자유 텍스트로 깊은 분석 수행 (토큰을 사고에 집중)
    Phase 2: Phase 1 분석을 바탕으로 구조화된 JSON 결론 생성
    """
    print(f"  [Stage 1] {agent['name']} 독립 리뷰 중 (Phase 1: 깊은 분석)...")

    # ── Phase 1 프롬프트: 자유 텍스트 분석 ──
    raw_section = ""
    if raw_interview_text:
        raw_excerpt = raw_interview_text[:8000]
        truncated_note = "" if len(raw_interview_text) <= 8000 else \
            f"\n(... 원본 {len(raw_interview_text):,}자 중 앞부분만 발췌)"
        raw_section = (
            f"\n\n=== 인터뷰 응답 원본 ===\n{raw_excerpt}{truncated_note}"
        )

    phase1_prompt = (
        f"아래 보고서를 당신의 전문 관점({agent['name']})에서 깊이 분석하세요.\n"
        f"JSON이나 형식에 신경쓰지 말고, 자유롭게 사고 과정을 서술하세요.\n\n"
        f"반드시 아래 5단계를 순서대로 수행하세요:\n\n"
        f"[STEP 1: 핵심 주장 식별]\n"
        f"이 보고서의 핵심 주장(claims) 3~5개를 나열하세요.\n"
        f"각 주장이 참이려면 어떤 전제가 필요한지 명시하세요.\n\n"
        f"[STEP 2: 주장-근거 매핑]\n"
        f"각 주장을 뒷받침하는 근거를 보고서에서 찾아 매핑하세요.\n"
        f"근거가 없거나 약한 주장을 표시하세요.\n"
        f"인터뷰 원본이 있다면, 보고서의 인용이 정확한지 대조하세요.\n\n"
        f"[STEP 3: 메커니즘 점검]\n"
        f"'데이터 → 결론' 사이의 논리적 연결이 타당한지 평가하세요.\n"
        f"논리적 비약이 있는 곳을 구체적으로 지적하세요.\n\n"
        f"[STEP 4: 반증 시도]\n"
        f"같은 데이터에서 다른 결론이 도출될 수 있는 경우를 최소 1개 제시하세요.\n"
        f"보고서의 결론이 틀릴 수 있는 구체적 시나리오를 서술하세요.\n\n"
        f"[STEP 5: 우선순위화]\n"
        f"발견한 문제를 '보고서 결론 변경 가능성' 기준으로 HIGH/MED/LOW 분류하세요.\n\n"
        f"=== 보고서 원문 ===\n{report_text}"
        f"{raw_section}"
    )

    phase1_response = await client.chat.completions.create(
        model=MODEL,
        temperature=TEMPERATURE,
        messages=[
            {"role": "system", "content": agent["system"]},
            {"role": "user", "content": phase1_prompt},
        ],
    )
    deep_analysis_text = phase1_response.choices[0].message.content
    print(f"  [Stage 1] {agent['name']} Phase 2: JSON 결론 생성 중...")

    # ── Phase 2 프롬프트: 분석을 JSON으로 구조화 ──
    phase2_prompt = (
        f"당신은 방금 아래와 같은 깊은 분석을 수행했습니다:\n\n"
        f"=== 당신의 분석 결과 ===\n{deep_analysis_text}\n\n"
        f"위 분석을 바탕으로, 시스템 프롬프트에 지정된 JSON 형식으로 최종 리뷰를 출력하세요.\n\n"
        f"규칙:\n"
        f"- deep_analysis 필드에 위 분석의 핵심을 요약하여 담으세요\n"
        f"- issues에는 반드시 [HIGH]/[MED]/[LOW] 태그를 붙이세요\n"
        f"- 각 issue는 '왜 문제인가 → 보고서 결론에 미치는 영향 → 수정 방향'을 포함하세요\n"
        f"- 피상적 지적(문장 교정, 누구나 할 수 있는 일반론)은 제외하세요\n"
        f"- JSON 외의 텍스트는 절대 출력하지 마세요"
    )

    phase2_response = await client.chat.completions.create(
        model=MODEL,
        temperature=TEMPERATURE,
        messages=[
            {"role": "system", "content": agent["system"]},
            {"role": "user", "content": phase2_prompt},
        ],
    )
    return parse_json_response(phase2_response.choices[0].message.content)


async def stage1_parallel(
    client: AsyncOpenAI,
    report_text: str,
    raw_interview_text: str = "",
) -> list[dict]:
    """4개 에이전트 병렬 독립 리뷰."""
    tasks = [independent_review(client, agent, report_text, raw_interview_text)
             for agent in AGENTS]
    return await asyncio.gather(*tasks)

# ── Stage 2a: 이슈 추출 ──────────────────────────────────────────────────────

async def stage2a_extract_issues(
    client: AsyncOpenAI,
    report_text: str,
    initial_reviews: list[dict],
) -> list[dict]:
    """4개 독립 리뷰에서 토론할 핵심 이슈를 추출."""
    print("  [Stage 2a] 핵심 이슈 추출 중...")
    reviews_text = "\n\n".join([
        f"[{AGENTS[i]['name']}]\n{json.dumps(r, ensure_ascii=False, indent=2)}"
        for i, r in enumerate(initial_reviews)
    ])
    response = await client.chat.completions.create(
        model=MODEL,
        temperature=TEMPERATURE,
        messages=[
            {"role": "system", "content": ISSUE_EXTRACTOR_SYSTEM},
            {"role": "user", "content": (
                f"아래 보고서 원문과 4개 에이전트의 독립 리뷰를 분석해서 "
                f"토론이 필요한 핵심 이슈를 추출하세요.\n\n"
                f"=== 보고서 원문 (요약) ===\n{report_text[:3000]}\n\n"
                f"=== 4개 에이전트 독립 리뷰 ===\n{reviews_text}"
            )},
        ],
    )
    result = parse_json_response(response.choices[0].message.content)
    issues = result.get("issues", [])
    print(f"    → {len(issues)}개 이슈 추출 완료")
    for iss in issues:
        print(f"      [{iss.get('severity', '?').upper()}] {iss.get('id')}: {iss.get('title')}")
    return issues

# ── Stage 2b: 이슈별 토론 ────────────────────────────────────────────────────

@dataclass
class DebateEntry:
    """단일 에이전트의 단일 이슈에 대한 토론 응답."""
    agent_id: str
    agent_name: str
    issue_id: str
    round_num: int
    stance: str           # "agree" | "disagree" | "conditional"
    reason: str           # 입장의 근거
    evidence: str         # 보고서 내 구체적 근거 (인용/수치)
    revision: str         # 이전 입장에서 변경된 부분 (Round 1은 "초기 입장")
    original_position: str  # 이전 라운드 stance (Round 1은 "N/A")


@dataclass
class IssueConclusion:
    """이슈별 토론 결론."""
    issue_id: str
    issue_title: str
    status: str           # "consensus" | "disagreement"
    final_round: int      # 합의/종료된 라운드
    agree_agents: list[str] = field(default_factory=list)
    disagree_agents: list[str] = field(default_factory=list)
    consensus_summary: str = ""
    dissent_summary: str = ""


async def debate_one_issue_one_agent(
    client: AsyncOpenAI,
    agent: dict,
    issue: dict,
    report_text: str,
    previous_stances: list[dict],
    own_previous: dict | None,
    round_num: int,
    raw_interview_text: str = "",
) -> dict:
    """한 에이전트가 하나의 이슈에 대해 토론 응답을 생성."""
    # 다른 에이전트들의 이전 라운드 입장 정리
    others_text = ""
    if previous_stances:
        others_parts = []
        for ps in previous_stances:
            if ps["agent_id"] != agent["id"]:
                others_parts.append(
                    f"[{ps['agent_name']}] stance: {ps['stance']}\n"
                    f"  근거: {ps['reason']}\n"
                    f"  증거: {ps['evidence']}"
                )
        others_text = "\n\n".join(others_parts)

    own_text = ""
    if own_previous:
        own_text = (
            f"당신의 이전 입장: {own_previous['stance']}\n"
            f"이전 근거: {own_previous['reason']}"
        )

    round_instruction = ""
    if round_num == 1:
        round_instruction = (
            "이것은 첫 번째 라운드입니다.\n\n"
            "★ 중요 규칙: Round 1에서는 'agree'를 선택할 수 없습니다. ★\n"
            "반드시 'disagree' 또는 'conditional'로만 응답하세요.\n"
            "이유: 너무 쉽게 합의하면 깊은 토론이 불가능합니다.\n"
            "당신의 전문 관점에서 이 이슈의 다른 측면, 반례, 또는 추가 조건을 제시하세요.\n\n"
            "분석 절차:\n"
            "1. 이 이슈의 핵심 메커니즘: \"왜 이것이 문제인가? 보고서 결론에 어떤 영향?\"\n"
            "2. 당신의 전문 관점에서 다른 에이전트가 놓칠 수 있는 측면을 찾으세요.\n"
            "3. 반증 시도: 이 이슈가 실제로는 문제가 아니거나, 다른 문제가 더 심각할 시나리오.\n"
            "4. 위 분석을 종합하여 conditional 또는 disagree 입장을 밝히세요."
        )
    else:
        round_instruction = (
            f"이것은 Round {round_num} 토론입니다.\n"
            f"다른 에이전트들의 입장을 참고하되, 당신은 반드시 "
            f"{agent['name']} 관점에서만 판단하세요.\n\n"
            f"분석 절차:\n"
            f"1. 상대방 논증의 메커니즘을 분석하세요: "
            f"상대방의 근거가 결론을 지지하는 논리적 경로가 타당한가?\n"
            f"2. 반증 시도: 상대방의 주장이 틀릴 수 있는 구체적 시나리오를 제시하세요.\n"
            f"3. 메커니즘 비교: 같은 데이터/근거에서 다른 결론이 도출될 수 있는 경로를 검토하세요.\n"
            f"4. 위 분석을 종합하여 입장을 확정하세요. "
            f"입장을 바꾸는 경우 revision에 '무엇을 왜 바꿨는지' 명시하세요."
        )

    user_prompt = (
        f"{round_instruction}\n\n"
        f"=== 토론 이슈 ===\n"
        f"ID: {issue['id']}\n"
        f"제목: {issue['title']}\n"
        f"설명: {issue['description']}\n"
        f"핵심 질문: {issue['debate_question']}\n\n"
    )
    if others_text:
        user_prompt += f"=== 다른 에이전트들의 입장 ===\n{others_text}\n\n"
    if own_text:
        user_prompt += f"=== 당신의 이전 입장 ===\n{own_text}\n\n"

    user_prompt += f"=== 보고서 관련 내용 (참고) ===\n{report_text[:2000]}\n\n"

    if raw_interview_text:
        user_prompt += (
            f"=== 인터뷰 응답 원본 (발췌) ===\n{raw_interview_text[:4000]}\n"
            f"원본 데이터와 보고서의 일치 여부도 판단 근거에 포함하세요.\n\n"
        )

    user_prompt += (
        f"중요: 아래 JSON 형식 하나만 출력하세요. JSON 외의 텍스트는 절대 쓰지 마세요.\n"
        f"분석 절차의 사고 과정은 각 필드 안에 담으세요.\n\n"
        f'{{\n'
        f'  "mechanism_analysis": "이 이슈의 근본 원인과 보고서 결론에 미치는 영향 경로 (2~3문장)",\n'
        f'  "counter_scenario": "이 이슈가 문제가 아닐 수 있는 시나리오, 또는 상대방 주장의 반례 (1~2문장)",\n'
        f'  "stance": "agree|disagree|conditional",\n'
        f'  "reason": "입장의 핵심 근거 — 반드시 메커니즘 수준의 논거 포함 (2~3문장)",\n'
        f'  "evidence": "보고서/인터뷰 원본 내 구체적 근거 (수치, 페이지, 직접 인용)",\n'
        f'  "revision": "이전 입장에서 변경된 부분과 이유 (Round 1이면 \'초기 입장\')",\n'
        f'  "recommendation": "이 이슈에 대한 구체적 수정 제안 — 무엇을 어떻게 바꿔야 보고서가 개선되는지 (1~2문장)"\n'
        f'}}'
    )

    response = await client.chat.completions.create(
        model=MODEL,
        temperature=TEMPERATURE,
        messages=[
            {"role": "system", "content": agent["system"]},
            {"role": "user", "content": user_prompt},
        ],
    )
    result = parse_json_response(response.choices[0].message.content)
    result["agent_id"] = agent["id"]
    result["agent_name"] = agent["name"]
    result["issue_id"] = issue["id"]
    result["round_num"] = round_num
    return result


async def stage2b_issue_debate(
    client: AsyncOpenAI,
    report_text: str,
    issues: list[dict],
    initial_reviews: list[dict],
    raw_interview_text: str = "",
) -> tuple[dict[str, list[dict]], dict[str, IssueConclusion]]:
    """
    이슈별 토론 실행.

    Returns:
        debate_log: {issue_id: [라운드별 응답 리스트]} — 전체 토론 기록
        conclusions: {issue_id: IssueConclusion} — 이슈별 최종 결론
    """
    debate_log: dict[str, list[dict]] = {iss["id"]: [] for iss in issues}
    conclusions: dict[str, IssueConclusion] = {}

    for iss in issues:
        issue_id = iss["id"]
        print(f"\n  [Stage 2b] 이슈 토론: {issue_id} — {iss['title']}")
        current_stances: list[dict] = []

        for round_num in range(1, MAX_ROUNDS + 1):
            print(f"    Round {round_num}/{MAX_ROUNDS}...")
            round_responses = []

            # 모든 에이전트가 동시에 응답 (병렬)
            tasks = []
            for agent in AGENTS:
                own_prev = None
                if current_stances:
                    own_prev = next(
                        (s for s in current_stances if s["agent_id"] == agent["id"]),
                        None
                    )
                tasks.append(debate_one_issue_one_agent(
                    client, agent, iss, report_text,
                    current_stances, own_prev, round_num, raw_interview_text
                ))
            round_responses = await asyncio.gather(*tasks)

            # 로그 기록
            debate_log[issue_id].extend(round_responses)
            current_stances = round_responses

            # 수렴 판정: agree + conditional 비율
            stances = [r.get("stance", "disagree") for r in round_responses]
            agree_count = sum(1 for s in stances if s in ("agree", "conditional"))
            agree_ratio = agree_count / len(AGENTS)

            agree_agents = [r["agent_name"] for r in round_responses
                           if r.get("stance") in ("agree", "conditional")]
            disagree_agents = [r["agent_name"] for r in round_responses
                              if r.get("stance") == "disagree"]

            print(f"      입장 분포: agree/conditional={agree_count}, "
                  f"disagree={len(AGENTS)-agree_count} "
                  f"(합의율: {agree_ratio:.0%})")

            if round_num == 1:
                # Round 1은 강제 이견 라운드이므로 합의 판정 건너뜀
                print(f"      → Round 1은 탐색 라운드, 합의 판정 건너뜀 → Round 2 진행")
                continue

            if agree_ratio >= CONV_THRESH:
                print(f"      → 합의 달성! Round {round_num}에서 종료")
                conclusions[issue_id] = IssueConclusion(
                    issue_id=issue_id,
                    issue_title=iss["title"],
                    status="consensus",
                    final_round=round_num,
                    agree_agents=agree_agents,
                    disagree_agents=disagree_agents,
                    consensus_summary=_build_consensus_summary(round_responses),
                )
                break
        else:
            # MAX_ROUNDS 도달, 합의 미달
            print(f"      → {MAX_ROUNDS}라운드 종료, 이견 유지")
            conclusions[issue_id] = IssueConclusion(
                issue_id=issue_id,
                issue_title=iss["title"],
                status="disagreement",
                final_round=MAX_ROUNDS,
                agree_agents=agree_agents,
                disagree_agents=disagree_agents,
                consensus_summary=_build_consensus_summary(round_responses),
                dissent_summary=_build_dissent_summary(round_responses),
            )

    return debate_log, conclusions


def _build_consensus_summary(responses: list[dict]) -> str:
    """합의 에이전트들의 공통 recommendation을 요약."""
    recs = [r.get("recommendation", "") for r in responses
            if r.get("stance") in ("agree", "conditional") and r.get("recommendation")]
    if not recs:
        return ""
    return " | ".join(recs[:3])


def _build_dissent_summary(responses: list[dict]) -> str:
    """이견 에이전트들의 반대 근거를 요약."""
    dissents = [f"{r['agent_name']}: {r.get('reason', '')}" for r in responses
                if r.get("stance") == "disagree"]
    return " | ".join(dissents[:2])

# ── Stage 3: Self-Refine ──────────────────────────────────────────────────────

async def self_refine_one(
    client: AsyncOpenAI,
    agent: dict,
    report_text: str,
    review: dict,
    debate_insights: str,
) -> dict:
    """단일 에이전트 자기 정제: 토론 결과를 반영하여 리뷰 개선."""
    # Step A: 피드백 생성 (토론 결과 참고)
    fb_response = await client.chat.completions.create(
        model=MODEL,
        temperature=TEMPERATURE,
        messages=[
            {"role": "system", "content": agent["system"]},
            {"role": "user", "content": (
                f"당신이 작성한 아래 리뷰를 검토하고, "
                f"개선할 점을 한국어로 간략히 서술하세요 (JSON 불필요).\n\n"
                f"=== 당신의 리뷰 ===\n"
                f"{json.dumps(review, ensure_ascii=False, indent=2)}\n\n"
                f"=== 이슈별 토론에서 얻은 인사이트 ===\n"
                f"{debate_insights}\n\n"
                f"토론에서 합의된 사항은 반영하고, "
                f"이견으로 남은 사항은 당신의 관점을 유지하되 이유를 보강하세요."
            )},
        ],
    )
    feedback = fb_response.choices[0].message.content

    # Step B: 피드백 반영 수정
    refined_response = await client.chat.completions.create(
        model=MODEL,
        temperature=TEMPERATURE,
        messages=[
            {"role": "system", "content": agent["system"]},
            {"role": "user", "content": (
                f"보고서 원문:\n{report_text[:3000]}\n\n"
                f"기존 리뷰:\n{json.dumps(review, ensure_ascii=False, indent=2)}\n\n"
                f"피드백:\n{feedback}\n\n"
                f"피드백을 반영해 리뷰를 개선하세요. JSON 형식으로만 응답하세요."
            )},
        ],
    )
    return parse_json_response(refined_response.choices[0].message.content)


async def stage3_self_refine(
    client: AsyncOpenAI,
    report_text: str,
    initial_reviews: list[dict],
    conclusions: dict[str, "IssueConclusion"],
) -> list[dict]:
    """4개 에이전트 병렬 Self-Refine (토론 결과 반영)."""
    print("  [Stage 3] Self-Refine 중 (토론 결과 반영)...")

    # 에이전트별 토론 인사이트 정리
    debate_insights_all = _format_debate_insights(conclusions)

    tasks = [
        self_refine_one(client, AGENTS[i], report_text, initial_reviews[i], debate_insights_all)
        for i in range(len(AGENTS))
    ]
    return await asyncio.gather(*tasks)


def _format_debate_insights(conclusions: dict[str, "IssueConclusion"]) -> str:
    """토론 결론을 Self-Refine에 전달할 텍스트로 포맷."""
    lines = []
    for cid, conc in conclusions.items():
        status_label = "합의" if conc.status == "consensus" else "이견 유지"
        lines.append(
            f"[{cid}] {conc.issue_title} → {status_label} (Round {conc.final_round})\n"
            f"  합의 에이전트: {', '.join(conc.agree_agents)}\n"
            f"  이견 에이전트: {', '.join(conc.disagree_agents) or '없음'}\n"
            f"  요약: {conc.consensus_summary}"
        )
    return "\n\n".join(lines)

# ── Stage 4: Aggregation ──────────────────────────────────────────────────────

async def stage4_aggregate(
    client: AsyncOpenAI,
    refined_reviews: list[dict],
    conclusions: dict[str, "IssueConclusion"],
) -> dict:
    """Aggregator 에이전트가 정제 리뷰 + 이슈별 토론 결론을 통합."""
    print("  [Stage 4] Aggregator 통합 중 (토론 결론 반영)...")
    reviews_text = "\n\n".join([
        f"[{AGENTS[i]['name']}]\n{json.dumps(r, ensure_ascii=False, indent=2)}"
        for i, r in enumerate(refined_reviews)
    ])
    debate_text = _format_debate_insights(conclusions)

    response = await client.chat.completions.create(
        model=MODEL,
        temperature=TEMPERATURE,
        messages=[
            {"role": "system", "content": AGGREGATOR_SYSTEM},
            {"role": "user", "content": (
                f"아래 4개 에이전트의 최종 리뷰와 이슈별 토론 결론을 통합해 "
                f"JSON 형식으로만 응답하세요.\n\n"
                f"=== 4개 에이전트 최종 리뷰 ===\n{reviews_text}\n\n"
                f"=== 이슈별 토론 결론 ===\n{debate_text}\n\n"
                f"합의된 이슈는 우선순위에 직접 반영하고, "
                f"이견이 있는 이슈는 disagreements에 기록하세요."
            )},
        ],
    )
    return parse_json_response(response.choices[0].message.content)


# ── Stage 5: PDF 생성 ─────────────────────────────────────────────────────────

def setup_fonts() -> bool:
    """한국어 폰트 등록."""
    font_candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",
        "C:/Windows/Fonts/malgun.ttf",
    ]
    for path in font_candidates:
        if Path(path).exists():
            try:
                pdfmetrics.registerFont(TTFont("Korean", path))
                return True
            except Exception:
                continue
    return False


def build_styles(has_korean_font: bool) -> dict:
    """보고서 스타일 정의."""
    base = getSampleStyleSheet()
    font = "Korean" if has_korean_font else "Helvetica"
    font_bold = "Korean" if has_korean_font else "Helvetica-Bold"

    return {
        "title": ParagraphStyle("title", fontName=font_bold, fontSize=18,
                                 textColor=colors.HexColor("#1F4980"),
                                 spaceAfter=6, alignment=TA_CENTER),
        "subtitle": ParagraphStyle("subtitle", fontName=font, fontSize=11,
                                    textColor=colors.HexColor("#4472C4"),
                                    spaceAfter=4, alignment=TA_CENTER),
        "section": ParagraphStyle("section", fontName=font_bold, fontSize=13,
                                   textColor=colors.HexColor("#1F4980"),
                                   spaceBefore=14, spaceAfter=6),
        "subsection": ParagraphStyle("subsection", fontName=font_bold, fontSize=11,
                                      textColor=colors.HexColor("#4472C4"),
                                      spaceBefore=8, spaceAfter=4),
        "body": ParagraphStyle("body", fontName=font, fontSize=9.5,
                                leading=14, spaceAfter=4),
        "small": ParagraphStyle("small", fontName=font, fontSize=8.5,
                                 textColor=colors.HexColor("#505050"),
                                 leading=13, spaceAfter=2),
        "bold_body": ParagraphStyle("bold_body", fontName=font_bold, fontSize=9.5,
                                     leading=14, spaceAfter=4),
        "caption": ParagraphStyle("caption", fontName=font, fontSize=8,
                                   textColor=colors.grey, alignment=TA_CENTER),
        "debate_agree": ParagraphStyle("debate_agree", fontName=font, fontSize=8.5,
                                        textColor=colors.HexColor("#1E7832"),
                                        leading=12, spaceAfter=2),
        "debate_disagree": ParagraphStyle("debate_disagree", fontName=font, fontSize=8.5,
                                           textColor=colors.HexColor("#C81E1E"),
                                           leading=12, spaceAfter=2),
        "debate_conditional": ParagraphStyle("debate_cond", fontName=font, fontSize=8.5,
                                              textColor=colors.HexColor("#B48200"),
                                              leading=12, spaceAfter=2),
    }


def agent_review_block(agent: dict, review: dict, styles: dict) -> list:
    """단일 에이전트 리뷰 블록 생성."""
    r, g, b = agent["color"]
    agent_color = colors.Color(r/255, g/255, b/255)
    light_color = colors.Color(r/255, g/255, b/255, alpha=0.08)

    elems = []
    grade = review.get("grade", "?")
    name = agent["name"]

    header_data = [[
        Paragraph(f"<b>{name}</b>", styles["subsection"]),
        Paragraph(f"<b>등급: {grade}</b>", styles["subsection"]),
    ]]
    header_table = Table(header_data, colWidths=[13*cm, 4*cm])
    header_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), light_color),
        ("LINEBELOW", (0,0), (-1,-1), 1.2, agent_color),
        ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
        ("RIGHTPADDING", (1,0), (1,0), 10),
        ("ALIGN", (1,0), (1,0), "RIGHT"),
    ]))
    elems.append(header_table)
    elems.append(Spacer(1, 4))

    elems.append(Paragraph("● 강점", styles["bold_body"]))
    for s in review.get("strengths", []):
        elems.append(Paragraph(f"  · {s}", styles["body"]))
    elems.append(Spacer(1, 4))

    elems.append(Paragraph("▲ 지적 사항", styles["bold_body"]))
    for issue in review.get("issues", []):
        elems.append(Paragraph(f"  · {issue}", styles["body"]))
    elems.append(Spacer(1, 4))

    elems.append(Paragraph("→ 수정 권고", styles["bold_body"]))
    for rec in review.get("recommendations", []):
        elems.append(Paragraph(f"  · {rec}", styles["body"]))
    elems.append(Spacer(1, 4))

    summary = review.get("summary", "")
    if summary:
        summary_data = [[Paragraph(f"<i>{summary}</i>", styles["small"])]]
        summary_table = Table(summary_data, colWidths=[17*cm])
        summary_table.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,-1), colors.Color(0.96, 0.96, 0.96)),
            ("LINERIGHT", (0,0), (0,-1), 3, agent_color),
            ("LEFTPADDING", (0,0), (-1,-1), 10),
            ("TOPPADDING", (0,0), (-1,-1), 6),
            ("BOTTOMPADDING", (0,0), (-1,-1), 6),
        ]))
        elems.append(summary_table)

    elems.append(Spacer(1, 10))
    return elems


def debate_process_section(
    issues: list[dict],
    debate_log: dict[str, list[dict]],
    conclusions: dict[str, "IssueConclusion"],
    styles: dict,
) -> list:
    """PDF에 '토론 과정' 섹션 생성 — v2의 핵심 추가 부분."""
    elems = []
    elems.append(Paragraph("2. Stage 2 — 이슈별 토론 과정", styles["section"]))
    elems.append(HRFlowable(width="100%", thickness=0.5,
                             color=colors.HexColor("#4472C4")))
    elems.append(Spacer(1, 6))

    # 토론 요약 통계
    total_issues = len(issues)
    consensus_count = sum(1 for c in conclusions.values() if c.status == "consensus")
    disagree_count = total_issues - consensus_count
    avg_rounds = (sum(c.final_round for c in conclusions.values()) / total_issues
                  if total_issues > 0 else 0)

    stats_text = (
        f"총 {total_issues}개 이슈 토론 | "
        f"합의 {consensus_count}건 · 이견 유지 {disagree_count}건 | "
        f"평균 {avg_rounds:.1f}라운드"
    )
    stats_data = [[Paragraph(f"<b>{stats_text}</b>", styles["body"])]]
    stats_table = Table(stats_data, colWidths=[17*cm])
    stats_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), colors.HexColor("#DCE8F8")),
        ("LINEBELOW", (0,0), (-1,-1), 1, colors.HexColor("#4472C4")),
        ("LEFTPADDING", (0,0), (-1,-1), 10),
        ("TOPPADDING", (0,0), (-1,-1), 8),
        ("BOTTOMPADDING", (0,0), (-1,-1), 8),
    ]))
    elems.append(stats_table)
    elems.append(Spacer(1, 10))

    # 이슈별 토론 상세
    for iss in issues:
        issue_id = iss["id"]
        conc = conclusions.get(issue_id)
        if not conc:
            continue

        severity = iss.get("severity", "medium").upper()
        status_label = "합의" if conc.status == "consensus" else "이견 유지"
        status_color = colors.HexColor("#1E7832") if conc.status == "consensus" \
                       else colors.HexColor("#C81E1E")

        # 이슈 헤더
        elems.append(Paragraph(
            f"<b>{issue_id}: {iss['title']}</b>  "
            f"<font size='8' color='grey'>[{severity}]</font>",
            styles["subsection"]
        ))
        elems.append(Paragraph(
            f"토론 질문: {iss.get('debate_question', '')}",
            styles["small"]
        ))
        elems.append(Spacer(1, 4))

        # 라운드별 입장 변화 테이블
        log_entries = debate_log.get(issue_id, [])
        if log_entries:
            # 라운드 수 파악
            max_round = max(e.get("round_num", 1) for e in log_entries)

            # 테이블 구성: [에이전트 | R1 | R2 | R3 | ...]
            header_row = ["에이전트"] + [f"R{r}" for r in range(1, max_round + 1)]
            table_data = [header_row]

            for agent in AGENTS:
                row = [Paragraph(f"<b>{agent['name']}</b>", styles["small"])]
                for rn in range(1, max_round + 1):
                    entry = next(
                        (e for e in log_entries
                         if e.get("agent_id") == agent["id"] and e.get("round_num") == rn),
                        None
                    )
                    if entry:
                        stance = entry.get("stance", "?")
                        stance_emoji = {"agree": "O", "disagree": "X",
                                        "conditional": "△"}.get(stance, "?")
                        stance_style = {
                            "agree": styles["debate_agree"],
                            "disagree": styles["debate_disagree"],
                            "conditional": styles["debate_conditional"],
                        }.get(stance, styles["small"])
                        row.append(Paragraph(f"<b>{stance_emoji}</b>", stance_style))
                    else:
                        row.append(Paragraph("-", styles["small"]))
                table_data.append(row)

            # 열 너비 계산
            agent_col_width = 4 * cm
            round_col_width = (13 * cm) / max(max_round, 1)
            col_widths = [agent_col_width] + [round_col_width] * max_round

            stance_table = Table(table_data, colWidths=col_widths)
            stance_table.setStyle(TableStyle([
                ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#F0F4FA")),
                ("GRID", (0,0), (-1,-1), 0.5, colors.HexColor("#CCCCCC")),
                ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
                ("ALIGN", (1,0), (-1,-1), "CENTER"),
                ("FONTSIZE", (0,0), (-1,-1), 8),
                ("TOPPADDING", (0,0), (-1,-1), 4),
                ("BOTTOMPADDING", (0,0), (-1,-1), 4),
            ]))
            elems.append(stance_table)
            elems.append(Spacer(1, 6))

            # 라운드별 발언 상세 (에이전트별 근거·증거·제안)
            for rn in range(1, max_round + 1):
                round_entries = [e for e in log_entries if e.get("round_num") == rn]
                if not round_entries:
                    continue

                elems.append(Paragraph(
                    f"<b>Round {rn} 토론 내용</b>",
                    styles["small"]
                ))
                elems.append(Spacer(1, 2))

                for entry in round_entries:
                    stance = entry.get("stance", "?")
                    stance_label = {"agree": "동의", "disagree": "반대",
                                    "conditional": "조건부"}.get(stance, stance)
                    agent_name = entry.get("agent_name", "?")
                    reason = entry.get("reason", "")
                    evidence = entry.get("evidence", "")
                    recommendation = entry.get("recommendation", "")
                    revision = entry.get("revision", "")

                    # 발언 내용 조합
                    detail_parts = []
                    if reason:
                        detail_parts.append(f"<b>근거:</b> {reason}")
                    if evidence:
                        detail_parts.append(f"<b>증거:</b> {evidence}")
                    if recommendation:
                        detail_parts.append(f"<b>제안:</b> {recommendation}")
                    if rn > 1 and revision and revision != "초기 입장":
                        detail_parts.append(f"<b>입장 변경:</b> {revision}")
                    detail_text = "<br/>".join(detail_parts)

                    stance_color_map = {
                        "agree": colors.HexColor("#1E7832"),
                        "disagree": colors.HexColor("#C81E1E"),
                        "conditional": colors.HexColor("#B48200"),
                    }
                    line_color = stance_color_map.get(stance, colors.grey)

                    row_data = [[
                        Paragraph(
                            f"<b>{agent_name}</b> <font size='7' color='grey'>[{stance_label}]</font>",
                            styles["small"]
                        ),
                        Paragraph(detail_text, styles["small"]),
                    ]]
                    detail_table = Table(row_data, colWidths=[3.5*cm, 13.5*cm])
                    detail_table.setStyle(TableStyle([
                        ("VALIGN", (0,0), (-1,-1), "TOP"),
                        ("LINERIGHT", (0,0), (0,-1), 2, line_color),
                        ("LEFTPADDING",  (0,0), (-1,-1), 4),
                        ("RIGHTPADDING", (0,0), (-1,-1), 4),
                        ("TOPPADDING",   (0,0), (-1,-1), 3),
                        ("BOTTOMPADDING",(0,0), (-1,-1), 3),
                    ]))
                    elems.append(detail_table)
                    elems.append(Spacer(1, 2))

                elems.append(Spacer(1, 4))

        # 결론 박스
        conc_bg = colors.Color(0.93, 0.98, 0.93) if conc.status == "consensus" \
                  else colors.Color(0.99, 0.94, 0.94)
        conc_text = f"<b>결론: {status_label}</b> (Round {conc.final_round})"
        if conc.consensus_summary:
            conc_text += f"<br/>{conc.consensus_summary}"
        if conc.dissent_summary:
            conc_text += f"<br/>이견: {conc.dissent_summary}"

        conc_data = [[Paragraph(conc_text, styles["small"])]]
        conc_table = Table(conc_data, colWidths=[17*cm])
        conc_table.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,-1), conc_bg),
            ("LINERIGHT", (0,0), (-1,-1), 3, status_color),
            ("LEFTPADDING", (0,0), (-1,-1), 10),
            ("TOPPADDING", (0,0), (-1,-1), 6),
            ("BOTTOMPADDING", (0,0), (-1,-1), 6),
        ]))
        elems.append(conc_table)
        elems.append(Spacer(1, 12))

    return elems


def priority_block(items: list, level: str, styles: dict) -> list:
    """HIGH/MED/LOW 우선순위 블록 생성."""
    color_map = {
        "HIGH": colors.HexColor("#C81E1E"),
        "MED":  colors.HexColor("#B48200"),
        "LOW":  colors.HexColor("#1E7832"),
    }
    bg_map = {
        "HIGH": colors.Color(0.99, 0.94, 0.94),
        "MED":  colors.Color(0.99, 0.98, 0.92),
        "LOW":  colors.Color(0.93, 0.98, 0.93),
    }
    col = color_map.get(level, colors.grey)
    bg  = bg_map.get(level, colors.white)

    elems = []
    for item in items:
        title  = item.get("title", "")
        detail = item.get("detail", "")
        effort = item.get("effort", "")
        content = [
            [Paragraph(f"<b>[{level}] {title}</b>  "
                       f"<font size='8' color='grey'>수정 난이도: {effort}</font>",
                       styles["bold_body"])],
            [Paragraph(detail, styles["body"])],
        ]
        t = Table(content, colWidths=[17*cm])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,-1), bg),
            ("LINERIGHT",  (0,0), (-1,-1), 3, col),
            ("LEFTPADDING",   (0,0), (-1,-1), 10),
            ("TOPPADDING",    (0,0), (0, 0),  6),
            ("BOTTOMPADDING", (0,0), (-1,-1), 6),
            ("GRID", (0,0), (-1,-1), 0.3, colors.Color(0.88, 0.88, 0.88)),
        ]))
        elems.append(t)
        elems.append(Spacer(1, 4))
    return elems


# ── 토론 프로세스 로그 저장 (내부 추적용) ────────────────────────────────────

def save_debate_log_json(
    output_path: str,
    issues: list[dict],
    debate_log: dict[str, list[dict]],
    conclusions: dict[str, "IssueConclusion"],
    stage1_reviews: list[dict],
    stage3_reviews: list[dict],
    aggregated: dict,
) -> None:
    """토론 전체 과정을 JSON으로 저장 (프로그래밍적 분석용)."""
    log_data = {
        "metadata": {
            "pipeline_version": "v2-structured-debate",
            "generated_at": datetime.now().isoformat(),
            "model": MODEL,
            "temperature": TEMPERATURE,
            "max_rounds": MAX_ROUNDS,
            "convergence_threshold": CONV_THRESH,
        },
        "agents": [
            {"id": a["id"], "name": a["name"], "expertise": a.get("expertise", [])}
            for a in AGENTS
        ],
        "stage1_independent_reviews": {
            AGENTS[i]["id"]: review for i, review in enumerate(stage1_reviews)
        },
        "stage2_issues": issues,
        "stage2_debate_log": debate_log,
        "stage2_conclusions": {
            cid: {
                "issue_id": conc.issue_id,
                "issue_title": conc.issue_title,
                "status": conc.status,
                "final_round": conc.final_round,
                "agree_agents": conc.agree_agents,
                "disagree_agents": conc.disagree_agents,
                "consensus_summary": conc.consensus_summary,
                "dissent_summary": conc.dissent_summary,
            }
            for cid, conc in conclusions.items()
        },
        "stage3_refined_reviews": {
            AGENTS[i]["id"]: review for i, review in enumerate(stage3_reviews)
        },
        "stage4_aggregated": aggregated,
        "summary_stats": {
            "total_issues": len(issues),
            "consensus_count": sum(1 for c in conclusions.values() if c.status == "consensus"),
            "disagreement_count": sum(1 for c in conclusions.values() if c.status != "consensus"),
            "avg_rounds_per_issue": (
                sum(c.final_round for c in conclusions.values()) / len(conclusions)
                if conclusions else 0
            ),
            "total_api_calls_estimate": _estimate_api_calls(issues, conclusions),
        },
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(log_data, f, ensure_ascii=False, indent=2)
    print(f"  → 토론 로그 JSON 저장: {output_path}")


def save_debate_log_markdown(
    output_path: str,
    issues: list[dict],
    debate_log: dict[str, list[dict]],
    conclusions: dict[str, "IssueConclusion"],
    stage1_reviews: list[dict],
) -> None:
    """토론 전체 과정을 마크다운으로 저장 (사람이 읽기 쉬운 형태)."""
    lines = []
    lines.append("# MindLens 토론 프로세스 로그\n")
    lines.append(f"생성일: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
    lines.append(f"모델: {MODEL} | 온도: {TEMPERATURE} | 최대 라운드: {MAX_ROUNDS}\n")

    # 요약 통계
    total = len(issues)
    consensus = sum(1 for c in conclusions.values() if c.status == "consensus")
    lines.append(f"\n## 요약 통계\n")
    lines.append(f"- 추출된 이슈: {total}개")
    lines.append(f"- 합의 도달: {consensus}건")
    lines.append(f"- 이견 유지: {total - consensus}건")
    avg_r = sum(c.final_round for c in conclusions.values()) / total if total else 0
    lines.append(f"- 평균 토론 라운드: {avg_r:.1f}회\n")

    # Stage 1 요약
    lines.append("\n## Stage 1: 독립 리뷰 요약\n")
    for i, review in enumerate(stage1_reviews):
        a = AGENTS[i]
        lines.append(f"### {a['name']} (등급: {review.get('grade', '?')})")
        lines.append(f"**강점**: {', '.join(review.get('strengths', []))}")
        lines.append(f"**지적**: {', '.join(review.get('issues', []))}")
        lines.append(f"**총평**: {review.get('summary', '')}\n")

    # 이슈별 토론 상세
    lines.append("\n## Stage 2: 이슈별 토론 상세\n")
    for iss in issues:
        issue_id = iss["id"]
        conc = conclusions.get(issue_id)
        if not conc:
            continue

        status_emoji = "✅" if conc.status == "consensus" else "⚠️"
        lines.append(f"### {issue_id}: {iss['title']} {status_emoji}")
        lines.append(f"- **심각도**: {iss.get('severity', '?')}")
        lines.append(f"- **토론 질문**: {iss.get('debate_question', '')}")
        lines.append(f"- **결과**: {conc.status} (Round {conc.final_round}에서 종료)")
        lines.append(f"- **합의 에이전트**: {', '.join(conc.agree_agents) or '없음'}")
        lines.append(f"- **이견 에이전트**: {', '.join(conc.disagree_agents) or '없음'}")
        lines.append("")

        # 라운드별 상세
        log_entries = debate_log.get(issue_id, [])
        if log_entries:
            max_round = max(e.get("round_num", 1) for e in log_entries)
            for rn in range(1, max_round + 1):
                lines.append(f"#### Round {rn}")
                round_entries = [e for e in log_entries if e.get("round_num") == rn]
                for entry in round_entries:
                    stance = entry.get("stance", "?")
                    stance_mark = {"agree": "✅", "disagree": "❌", "conditional": "⚠️"}.get(stance, "?")
                    lines.append(f"- **{entry.get('agent_name', '?')}** {stance_mark} `{stance}`")
                    lines.append(f"  - 근거: {entry.get('reason', '')}")
                    lines.append(f"  - 증거: {entry.get('evidence', '')}")
                    if entry.get("revision") and entry["revision"] != "초기 입장":
                        lines.append(f"  - 🔄 **변경**: {entry['revision']}")
                    if entry.get("recommendation"):
                        lines.append(f"  - 💡 권고: {entry['recommendation']}")
                lines.append("")

        # 결론 박스
        if conc.consensus_summary:
            lines.append(f"> **합의 요약**: {conc.consensus_summary}")
        if conc.dissent_summary:
            lines.append(f"> **이견 요약**: {conc.dissent_summary}")
        lines.append("\n---\n")

    # 입장 변화 추적 테이블
    lines.append("\n## 에이전트별 입장 변화 요약\n")
    lines.append("| 이슈 | " + " | ".join(a["name"] for a in AGENTS) + " | 결과 |")
    lines.append("|" + "---|" * (len(AGENTS) + 2))
    for iss in issues:
        issue_id = iss["id"]
        conc = conclusions.get(issue_id)
        if not conc:
            continue
        row = f"| {iss['title'][:20]} |"
        log_entries = debate_log.get(issue_id, [])
        for agent in AGENTS:
            # 최종 라운드의 stance
            final = [e for e in log_entries
                     if e.get("agent_id") == agent["id"]
                     and e.get("round_num") == conc.final_round]
            if final:
                stance = final[0].get("stance", "?")
                mark = {"agree": "O", "disagree": "X", "conditional": "△"}.get(stance, "?")
                # 입장 변화 여부 확인
                first = [e for e in log_entries
                         if e.get("agent_id") == agent["id"] and e.get("round_num") == 1]
                if first and first[0].get("stance") != stance:
                    first_stance = first[0].get("stance", "?")
                    first_mark = {"agree": "O", "disagree": "X", "conditional": "△"}.get(first_stance, "?")
                    mark += f"←{first_mark}"
                row += f" {mark} |"
            else:
                row += " - |"
        status_mark = "합의" if conc.status == "consensus" else "이견"
        row += f" {status_mark} |"
        lines.append(row)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  → 토론 로그 MD 저장: {output_path}")


def _estimate_api_calls(issues: list[dict], conclusions: dict) -> int:
    """API 호출 수 추정 (비용 추적용)."""
    # Stage 1: 4 calls
    # Stage 2a: 1 call
    # Stage 2b: issues * rounds * agents
    # Stage 3: 4 * 2 = 8 calls (feedback + refine)
    # Stage 4: 1 call
    stage1 = 4
    stage2a = 1
    stage2b = sum(c.final_round * len(AGENTS) for c in conclusions.values())
    stage3 = len(AGENTS) * 2
    stage4 = 1
    return stage1 + stage2a + stage2b + stage3 + stage4


def generate_pdf(
    output_path: str,
    report_filename: str,
    agent_reviews: list[dict],
    issues: list[dict],
    debate_log: dict[str, list[dict]],
    conclusions: dict[str, "IssueConclusion"],
    aggregated: dict,
) -> None:
    """리뷰 결과를 PDF로 저장 (토론 과정 섹션 포함)."""
    print("  [Stage 5] PDF 생성 중...")
    has_font = setup_fonts()
    styles = build_styles(has_font)

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=2.5*cm, rightMargin=2.5*cm,
        topMargin=2.5*cm, bottomMargin=2.5*cm,
    )
    story = []

    # ── 표지 ──────────────────────────────────────────────────────────────────
    total_issues = len(issues)
    consensus_count = sum(1 for c in conclusions.values() if c.status == "consensus")
    avg_rounds = (sum(c.final_round for c in conclusions.values()) / total_issues
                  if total_issues > 0 else 0)

    story.append(Spacer(1, 1.5*cm))
    story.append(Paragraph("MindLens Multi-Agent 리뷰 보고서", styles["title"]))
    story.append(Paragraph(f"대상: {report_filename}", styles["subtitle"]))
    story.append(Paragraph(
        f"생성일: {datetime.now().strftime('%Y-%m-%d %H:%M')}  |  "
        f"파이프라인: Issue-Based Structured Debate v2",
        styles["subtitle"]
    ))
    story.append(Spacer(1, 0.3*cm))
    story.append(HRFlowable(width="100%", thickness=1.5,
                             color=colors.HexColor("#4472C4")))
    story.append(Spacer(1, 0.3*cm))

    # 리뷰 방식 설명 박스
    method_text = (
        f"<b>리뷰 방식</b>  데이터분석가 / 전략컨설턴트 / 클라이언트대변인 / 학술검증자 "
        f"4개 전문가 에이전트가 독립 리뷰(Stage 1) → 이슈별 구조화 토론(Stage 2, "
        f"{total_issues}개 이슈, 합의 {consensus_count}건) → Self-Refine(Stage 3) → "
        f"Aggregator 통합(Stage 4) 순서로 보고서를 검토했습니다."
    )
    method_data = [[Paragraph(method_text, styles["small"])]]
    method_table = Table(method_data, colWidths=[17*cm])
    method_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), colors.HexColor("#F7F9FC")),
        ("LINEBELOW", (0,0), (-1,-1), 1, colors.HexColor("#4472C4")),
        ("LEFTPADDING", (0,0), (-1,-1), 10),
        ("TOPPADDING", (0,0), (-1,-1), 8),
        ("BOTTOMPADDING", (0,0), (-1,-1), 8),
    ]))
    story.append(method_table)
    story.append(Spacer(1, 0.5*cm))

    # 종합 등급 배너
    overall = aggregated.get("overall_grade", "?")
    grade_data = [[
        Paragraph(f"종합 등급", styles["subsection"]),
        Paragraph(f"<b>{overall}</b>", ParagraphStyle(
            "grade", fontName="Korean" if has_font else "Helvetica-Bold",
            fontSize=22, textColor=colors.HexColor("#1F4980"), alignment=TA_CENTER
        )),
        Paragraph(aggregated.get("final_summary", ""), styles["small"]),
    ]]
    grade_table = Table(grade_data, colWidths=[3*cm, 2.5*cm, 11.5*cm])
    grade_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), colors.HexColor("#DCE8F8")),
        ("LINEBELOW", (0,0), (-1,-1), 1.5, colors.HexColor("#1F4980")),
        ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
        ("ALIGN", (1,0), (1,0), "CENTER"),
        ("LEFTPADDING", (0,0), (-1,-1), 10),
        ("TOPPADDING", (0,0), (-1,-1), 10),
        ("BOTTOMPADDING", (0,0), (-1,-1), 10),
    ]))
    story.append(grade_table)
    story.append(Spacer(1, 0.8*cm))

    # ── Section 1: 독립 리뷰 ─────────────────────────────────────────────────
    story.append(Paragraph("1. Stage 1 — 독립 리뷰 (4개 에이전트)", styles["section"]))
    story.append(HRFlowable(width="100%", thickness=0.5,
                             color=colors.HexColor("#4472C4")))
    story.append(Spacer(1, 6))
    for i, review in enumerate(agent_reviews):
        story.extend(agent_review_block(AGENTS[i], review, styles))

    story.append(PageBreak())

    # ── Section 2: 토론 과정 (v2 핵심 추가) ──────────────────────────────────
    story.extend(debate_process_section(issues, debate_log, conclusions, styles))

    story.append(PageBreak())

    # ── Section 3: 합의 강점 ──────────────────────────────────────────────────
    story.append(Paragraph("3. 합의된 강점", styles["section"]))
    story.append(HRFlowable(width="100%", thickness=0.5,
                             color=colors.HexColor("#4472C4")))
    story.append(Spacer(1, 6))
    for s in aggregated.get("consensus_strengths", []):
        story.append(Paragraph(f"  ✓  {s}", styles["body"]))
    story.append(Spacer(1, 10))

    # ── Section 4: 우선순위별 개선 항목 ──────────────────────────────────────
    story.append(Paragraph("4. 우선순위별 개선 항목", styles["section"]))
    story.append(HRFlowable(width="100%", thickness=0.5,
                             color=colors.HexColor("#4472C4")))
    story.append(Spacer(1, 6))

    story.append(Paragraph("● HIGH — 즉시 수정 필요", styles["subsection"]))
    story.extend(priority_block(aggregated.get("high_priority", []), "HIGH", styles))

    story.append(Paragraph("● MEDIUM — 다음 버전 반영", styles["subsection"]))
    story.extend(priority_block(aggregated.get("medium_priority", []), "MED", styles))

    story.append(Paragraph("● LOW — 장기 개선 검토", styles["subsection"]))
    story.extend(priority_block(aggregated.get("low_priority", []), "LOW", styles))
    story.append(Spacer(1, 10))

    # ── Section 5: 이견 사항 ──────────────────────────────────────────────────
    disagreements = aggregated.get("disagreements", [])
    if disagreements:
        story.append(Paragraph("5. 에이전트 간 이견 (클라이언트 판단 필요)",
                                styles["section"]))
        story.append(HRFlowable(width="100%", thickness=0.5,
                                 color=colors.HexColor("#4472C4")))
        story.append(Spacer(1, 6))
        dis_rows = [["이견 주제", "한쪽 입장", "다른 입장"]]
        for d in disagreements:
            dis_rows.append([
                Paragraph(d.get("topic", ""), styles["small"]),
                Paragraph(d.get("side_a", ""), styles["small"]),
                Paragraph(d.get("side_b", ""), styles["small"]),
            ])
        dis_table = Table(dis_rows, colWidths=[4*cm, 6.5*cm, 6.5*cm])
        dis_table.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#1F4980")),
            ("TEXTCOLOR",  (0,0), (-1,0), colors.white),
            ("FONTNAME",   (0,0), (-1,0), "Korean" if has_font else "Helvetica-Bold"),
            ("FONTSIZE",   (0,0), (-1,0), 9),
            ("ROWBACKGROUNDS", (0,1), (-1,-1),
             [colors.white, colors.Color(0.96, 0.96, 0.96)]),
            ("GRID", (0,0), (-1,-1), 0.5, colors.HexColor("#CCCCCC")),
            ("VALIGN", (0,0), (-1,-1), "TOP"),
            ("LEFTPADDING",  (0,0), (-1,-1), 6),
            ("TOPPADDING",   (0,0), (-1,-1), 5),
            ("BOTTOMPADDING",(0,0), (-1,-1), 5),
        ]))
        story.append(dis_table)

    # ── Section 6: 수정 체크리스트 ────────────────────────────────────────────
    story.append(Spacer(1, 10))
    story.append(Paragraph("6. 최종 수정 체크리스트", styles["section"]))
    story.append(HRFlowable(width="100%", thickness=0.5,
                             color=colors.HexColor("#4472C4")))
    story.append(Spacer(1, 6))

    checklist_rows = [["우선순위", "항목", "수정 난이도"]]
    priority_color = {"HIGH": colors.Color(0.99,0.94,0.94),
                      "MED":  colors.Color(0.99,0.98,0.92),
                      "LOW":  colors.Color(0.93,0.98,0.93)}
    all_items = (
        [("HIGH", i) for i in aggregated.get("high_priority",   [])] +
        [("MED",  i) for i in aggregated.get("medium_priority", [])] +
        [("LOW",  i) for i in aggregated.get("low_priority",    [])]
    )
    for level, item in all_items:
        checklist_rows.append([
            Paragraph(f"<b>{level}</b>", styles["small"]),
            Paragraph(item.get("title", ""), styles["small"]),
            Paragraph(item.get("effort", ""), styles["small"]),
        ])

    check_table = Table(checklist_rows, colWidths=[2.5*cm, 12*cm, 2.5*cm])
    row_colors = []
    for idx, (level, _) in enumerate(all_items, 1):
        row_colors.append(("BACKGROUND", (0, idx), (-1, idx),
                           priority_color.get(level, colors.white)))
    check_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#1F4980")),
        ("TEXTCOLOR",  (0,0), (-1,0), colors.white),
        ("FONTNAME",   (0,0), (-1,0), "Korean" if has_font else "Helvetica-Bold"),
        ("FONTSIZE",   (0,0), (-1,0), 9),
        ("GRID", (0,0), (-1,-1), 0.5, colors.HexColor("#CCCCCC")),
        ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
        ("ALIGN", (0,0), (0,-1), "CENTER"),
        ("ALIGN", (2,0), (2,-1), "CENTER"),
        ("LEFTPADDING",  (0,0), (-1,-1), 6),
        ("TOPPADDING",   (0,0), (-1,-1), 5),
        ("BOTTOMPADDING",(0,0), (-1,-1), 5),
        *row_colors,
    ]))
    story.append(check_table)

    doc.build(story)
    print(f"  → PDF 저장 완료: {output_path}")


# ── Stage 6 & 7: Targeted Report Revision ──────────────────────────────────

TARGETED_EDIT_SYSTEM = textwrap.dedent("""
    당신은 보고서 수정 전문가(Deep Revision Director)입니다.

    당신의 역할:
    - 에이전트들의 깊은 분석 결과와 토론 결론을 바탕으로
    - 보고서의 구조적·논리적 문제를 해결하는 SURGICAL EDITS를 생성합니다
    - 원본의 95% 이상을 그대로 유지합니다
    - 단순 문장 교정이 아닌, 논리·근거·메커니즘 수준의 수정을 합니다

    ── 수정 판단 기준 (우선순위 순) ──
    1등급: 결론을 뒤집을 수 있는 데이터/논리 오류 (반드시 수정)
    2등급: 주장-근거 연결이 불명확하여 설득력이 약한 부분 (수정 권장)
    3등급: 클라이언트 의사결정에 필요한 정보가 누락된 부분 (보완 권장)
    ※ 단순 문장 표현/어감 수정은 하지 마세요

    ── 각 수정에 반드시 포함할 4가지 ──
    ① 문제(problem): 무엇이 잘못되었는가 — 구체적 근거 제시
    ② 영향(impact): 이것이 보고서의 신뢰도/활용도에 미치는 영향
    ③ 수정 방향(direction): 어떻게 고칠 것인가 — 수정 원리 명시
    ④ 기대 효과(expected_effect): 수정 후 보고서가 어떻게 개선되는가

    출력 형식: JSON 배열, 각 항목은 다음 구조:
    [
        {
            "location": "섹션명 또는 페이지 표시",
            "original_text": "수정 전 정확한 원문 (완전한 문장/단락)",
            "revised_text": "수정된 텍스트",
            "reason": "① 문제: ... ② 영향: ... ③ 수정 방향: ... ④ 기대 효과: ...",
            "priority": "HIGH|MED|LOW",
            "change_type": "modified|added|deleted"
        }
    ]

    규칙:
    - original_text는 보고서에서 찾을 수 있는 정확한 텍스트여야 합니다
    - 긴 문단은 문장 단위로 나누세요
    - 데이터/수치는 인터뷰 원본에 근거해서만 수정하세요
    - 구조나 제목은 건드리지 마세요 (별도 지시 없는 한)
    - 단순 어감/표현 교정은 하지 마세요 — 논리·구조·근거 수준의 수정만 하세요
    - HIGH 수정이 최소 3개 이상, 전체 10-15개 범위

    반드시 JSON 배열만 출력하세요. 다른 텍스트는 포함하지 마세요.
""").strip()


async def stage6_revise_report(
    client: AsyncOpenAI,
    report_text: str,
    raw_interview_text: str,
    aggregated: dict,
    conclusions: dict,
) -> tuple[str, list[dict]]:
    """
    Stage 6: Generate targeted edits for the report.

    Instead of asking the LLM to rewrite the entire report, we:
    1. Extract HIGH/MED priority feedback
    2. Ask the LLM to identify specific text that needs changing
    3. Get back a JSON array of surgical edits
    4. Apply these edits to the original text
    5. Return both the revised text and a log of changes

    Args:
        client: AsyncOpenAI client
        report_text: Original report markdown
        raw_interview_text: Raw interview responses for validation
        aggregated: Dictionary with high_priority, medium_priority, low_priority items
        conclusions: Dictionary of issue conclusions

    Returns:
        (revised_text, revision_log)
        - revised_text: Original text with targeted edits applied
        - revision_log: List of applied edits with metadata
    """
    print("  [Stage 6] Extracting targeted edits (surgical revision)...")

    # Compile HIGH/MED priority feedback
    feedback_parts = []

    for item in aggregated.get("high_priority", []):
        feedback_parts.append(
            f"[HIGH] {item.get('title', '')}: {item.get('detail', '')}"
        )

    for item in aggregated.get("medium_priority", []):
        feedback_parts.append(
            f"[MED] {item.get('title', '')}: {item.get('detail', '')}"
        )

    feedback_text = "\n".join(feedback_parts)

    # Format debate insights
    debate_summary = _format_debate_insights(conclusions)

    # Extract targeted edits from LLM
    edits = await _extract_targeted_edits(
        client, report_text, feedback_text, debate_summary, raw_interview_text
    )

    # Apply edits to original text
    revised_text = report_text
    applied_edits = []

    for edit in edits:
        original = edit.get("original_text", "").strip()
        revised = edit.get("revised_text", "").strip()

        if not original:
            continue

        # Try to find and replace the exact text
        if original in revised_text:
            revised_text = revised_text.replace(original, revised, 1)
            applied_edits.append(edit)
            print(f"    ✓ Applied: {edit.get('reason', 'No reason')}")
        else:
            # Fuzzy match attempt: find similar sentences
            found = False
            lines = revised_text.split("\n")
            for i, line in enumerate(lines):
                if original.split()[0] in line and len(original) > 20:
                    # Likely candidate - check if it's close enough
                    if any(word in line for word in original.split()[:3]):
                        lines[i] = revised
                        revised_text = "\n".join(lines)
                        applied_edits.append(edit)
                        found = True
                        print(f"    ✓ Applied (fuzzy): {edit.get('reason', 'No reason')}")
                        break

            if not found:
                print(f"    ⚠ Could not find exact text for: {edit.get('reason', 'No reason')}")

    return revised_text, applied_edits


async def _extract_targeted_edits(
    client: AsyncOpenAI,
    report_text: str,
    feedback_text: str,
    debate_summary: str,
    raw_interview_text: str,
) -> list[dict]:
    """
    Ask LLM to identify specific text passages that need revision.

    Returns a JSON array of targeted edits with:
    - location: where in the report
    - original_text: exact original passage
    - revised_text: the fixed version
    - reason: why it was changed
    - priority: HIGH/MED/LOW
    - change_type: modified/added/deleted
    """
    print("    → Calling LLM to identify targeted edits...")

    prompt = (
        f"아래 원본 보고서에 대해 다중 에이전트 깊은 분석과 토론을 거친 수정 피드백이 있습니다.\n\n"
        f"=== 원본 보고서 ===\n{report_text[:8000]}\n\n"
        f"=== 에이전트 분석 피드백 (HIGH/MED 우선순위) ===\n{feedback_text}\n\n"
        f"=== 이슈별 토론 결론 (메커니즘 분석 포함) ===\n{debate_summary}\n\n"
        f"=== 인터뷰 원본 (사실 검증 기준 자료) ===\n{raw_interview_text[:4000]}\n\n"
        f"위 피드백을 반영하여 보고서를 수정합니다.\n\n"
        f"=== 수정 절차 (이 순서로 수행) ===\n"
        f"STEP 1 — 피드백 우선순위 분류:\n"
        f"  피드백 중 '보고서 결론을 뒤집을 수 있는 문제'를 먼저 식별하세요.\n"
        f"  단순 표현/어감 교정은 제외하세요.\n\n"
        f"STEP 2 — 수정 영향 분석:\n"
        f"  각 수정이 보고서의 다른 부분에 파급 효과를 미치는지 확인하세요.\n"
        f"  한 곳을 고치면 다른 곳도 일관되게 수정해야 하는 경우를 파악하세요.\n\n"
        f"STEP 3 — 수정안 생성:\n"
        f"  각 수정마다 반드시 '① 문제 ② 영향 ③ 수정 방향 ④ 기대 효과'를 reason에 포함하세요.\n"
        f"  원본 텍스트의 95% 이상 유지, 최대 10-15개 수정.\n"
        f"  데이터/수치는 인터뷰 원본에만 근거해서 수정하세요.\n\n"
        f"JSON 배열로만 응답하세요."
    )

    response = await client.chat.completions.create(
        model="gpt-4o",  # MODEL constant
        temperature=0.3,  # TEMPERATURE constant
        messages=[
            {"role": "system", "content": TARGETED_EDIT_SYSTEM},
            {"role": "user", "content": prompt},
        ],
    )

    raw = response.choices[0].message.content
    cleaned = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()

    try:
        # Try to find JSON array in the response
        match = re.search(r"\[.*\]", cleaned, re.DOTALL)
        if match:
            edits = json.loads(match.group(0))
            print(f"    → Extracted {len(edits)} targeted edits")
            return edits
    except json.JSONDecodeError:
        pass

    print("    ⚠ Failed to parse targeted edits, returning empty list")
    return []


# ── Stage 7: 수정 지시서 PDF 생성 ─────────────────────────────────────────────

def generate_revision_guide_pdf(
    output_path: str,
    report_filename: str,
    revision_log: list[dict],
) -> None:
    """
    수정 지시서 PDF 생성 — 원본 보고서의 어디를 어떻게 수정해야 하는지 명확히 안내.

    원본 PDF를 재생성하지 않고, "수정해야 할 항목" 목록만 깔끔하게 문서화.
    보고서 작성자가 이 지시서를 보고 원본을 직접 수정하는 용도.
    """
    print("  [Stage 7a] 수정 지시서 PDF 생성 중...")

    has_font = setup_fonts()
    styles = build_styles(has_font)

    doc = SimpleDocTemplate(
        output_path, pagesize=A4,
        leftMargin=2.5*cm, rightMargin=2.5*cm,
        topMargin=2.5*cm, bottomMargin=2.5*cm,
    )
    story = []

    # ── 표지 ──
    story.append(Spacer(1, 1.5*cm))
    story.append(Paragraph("MindLens 수정 지시서", styles["title"]))
    story.append(Paragraph(f"대상: {report_filename}", styles["subtitle"]))
    story.append(Paragraph(
        f"생성일: {datetime.now().strftime('%Y-%m-%d %H:%M')}  |  "
        f"Multi-Agent Review 기반 Surgical Edits",
        styles["subtitle"]
    ))
    story.append(Spacer(1, 0.3*cm))
    story.append(HRFlowable(width="100%", thickness=1.5,
                             color=colors.HexColor("#86BC25")))
    story.append(Spacer(1, 0.5*cm))

    # ── 수정 요약 배너 ──
    total = len(revision_log)
    high_n = sum(1 for r in revision_log if r.get("priority") == "HIGH")
    med_n  = sum(1 for r in revision_log if r.get("priority") == "MED")
    low_n  = total - high_n - med_n

    banner = (
        f"<b>수정 항목 요약</b>  "
        f"총 {total}건  |  HIGH {high_n}건 · MED {med_n}건 · LOW {low_n}건"
    )
    ban_data = [[Paragraph(banner, styles["body"])]]
    ban_table = Table(ban_data, colWidths=[17*cm])
    ban_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), colors.HexColor("#F0F7E6")),
        ("LINEBELOW", (0,0), (-1,-1), 1, colors.HexColor("#86BC25")),
        ("LEFTPADDING", (0,0), (-1,-1), 10),
        ("TOPPADDING", (0,0), (-1,-1), 8),
        ("BOTTOMPADDING", (0,0), (-1,-1), 8),
    ]))
    story.append(ban_table)
    story.append(Spacer(1, 0.8*cm))

    # ── 사용 안내 ──
    guide_text = (
        "이 문서는 MindLens 에이전트 리뷰 결과를 바탕으로 생성된 수정 지시서입니다. "
        "각 항목의 '원본 텍스트'를 보고서에서 찾아 '수정 텍스트'로 교체하세요. "
        "원본 보고서의 구조와 흐름은 그대로 유지하되, 아래 지적 사항만 반영하면 됩니다."
    )
    story.append(Paragraph(guide_text, styles["body"]))
    story.append(Spacer(1, 0.6*cm))

    # ── 우선순위별 수정 항목 ──
    priority_groups = [
        ("HIGH", [r for r in revision_log if r.get("priority") == "HIGH"],
         colors.HexColor("#C62828"), colors.HexColor("#FFF5F5")),
        ("MED",  [r for r in revision_log if r.get("priority") == "MED"],
         colors.HexColor("#F57C00"), colors.HexColor("#FFFBF0")),
        ("LOW",  [r for r in revision_log if r.get("priority") == "LOW"],
         colors.HexColor("#2E7D32"), colors.HexColor("#F5FFF5")),
    ]

    item_num = 0
    for level, items, accent, bg in priority_groups:
        if not items:
            continue

        # 우선순위 헤더
        level_labels = {"HIGH": "즉시 수정 필요", "MED": "다음 버전 반영 권장", "LOW": "장기 개선 검토"}
        story.append(Paragraph(
            f"<b>{level} — {level_labels.get(level, '')}</b>  ({len(items)}건)",
            styles["subsection"]
        ))
        story.append(Spacer(1, 4))

        for edit in items:
            item_num += 1
            location = edit.get("location", "위치 미상")
            reason   = edit.get("reason", "수정 사유 없음")
            orig     = edit.get("original_text", "").strip()
            revised  = edit.get("revised_text", "").strip()
            ctype    = edit.get("change_type", "modified")

            # 아이템 카드
            card_content = []

            # 번호 + 위치 + 사유
            header_text = (
                f"<b>#{item_num}</b>  "
                f"<font color='#6B7280'>[{location}]</font>  "
                f"<font color='#1E2761'>{reason}</font>"
            )
            card_content.append([Paragraph(header_text, styles["body"])])

            # 원본 → 수정 비교
            if orig and ctype != "added":
                safe_orig = orig.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                orig_para = Paragraph(
                    f"<font color='#C62828'><b>원본:</b></font> {safe_orig}",
                    styles["small"]
                )
                card_content.append([orig_para])

            if revised:
                safe_rev = revised.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                action_label = "추가" if ctype == "added" else "수정"
                rev_para = Paragraph(
                    f"<font color='#2E7D32'><b>{action_label}:</b></font> {safe_rev}",
                    styles["small"]
                )
                card_content.append([rev_para])

            card_table = Table(card_content, colWidths=[16.5*cm])
            card_table.setStyle(TableStyle([
                ("BACKGROUND", (0,0), (-1,-1), bg),
                ("LINELEFT", (0,0), (0,-1), 3, accent),
                ("LEFTPADDING", (0,0), (-1,-1), 12),
                ("TOPPADDING", (0,0), (0,0), 8),
                ("BOTTOMPADDING", (0,-1), (-1,-1), 8),
                ("TOPPADDING", (0,1), (-1,-1), 4),
                ("BOTTOMPADDING", (0,0), (-1,0), 4),
            ]))
            story.append(KeepTogether([card_table]))
            story.append(Spacer(1, 8))

        story.append(Spacer(1, 6))

    doc.build(story)
    print(f"  → 수정 지시서 PDF 저장: {output_path}")


def generate_revised_pdf_from_json(
    report_data_path: str,
    renderer_path: str,
    output_path: str,
    revision_log: list[dict],
) -> bool:
    """
    report_data.json에 surgical edit을 적용한 뒤
    report_renderer.py로 원본과 동일한 양식의 수정 보고서 PDF를 생성한다.

    핵심 원리:
    - report_data.json = 보고서의 모든 텍스트가 담긴 JSON 데이터
    - report_renderer.py = JSON → PDF 렌더러 (레이아웃/디자인 고정)
    - surgical edit의 original_text를 JSON 데이터 내에서 찾아 revised_text로 교체
    - 수정된 JSON으로 렌더러를 실행하면 원본과 동일한 양식의 수정 PDF 생성

    Args:
        report_data_path: report_data.json 파일 경로
        renderer_path:    report_renderer.py 파일 경로
        output_path:      수정된 PDF 저장 경로
        revision_log:     Stage 6에서 생성된 surgical edits 리스트

    Returns:
        True if PDF was generated successfully, False otherwise
    """
    import subprocess, sys

    print("  [Stage 7] JSON 데이터 기반 수정 보고서 PDF 생성 중...")

    if not Path(report_data_path).exists():
        print(f"    ⚠ 보고서 데이터 파일 없음: {report_data_path}")
        return False
    if not Path(renderer_path).exists():
        print(f"    ⚠ 렌더러 파일 없음: {renderer_path}")
        return False

    # 1. 원본 JSON 데이터 로드
    with open(report_data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 2. JSON을 하나의 문자열로 직렬화 (검색·교체용)
    data_str = json.dumps(data, ensure_ascii=False, indent=2)

    # 3. Surgical edits를 JSON 텍스트에 적용
    applied = 0
    for edit in revision_log:
        orig = edit.get("original_text", "").strip()
        revised = edit.get("revised_text", "").strip()
        if not orig or not revised or orig == revised:
            continue

        # 3a. 직접 매칭
        if orig in data_str:
            data_str = data_str.replace(orig, revised, 1)
            applied += 1
            print(f"    ✓ 직접 매칭: {edit.get('reason', '')[:60]}")
            continue

        # 3b. 부분 매칭 (앞 30자 + 뒤 20자 기반)
        if len(orig) > 30:
            head = orig[:30]
            tail = orig[-20:] if len(orig) > 20 else orig[-10:]
            if head in data_str:
                idx = data_str.index(head)
                end_search = min(idx + len(orig) + 100, len(data_str))
                segment = data_str[idx:end_search]
                if tail in segment:
                    tail_pos = segment.index(tail) + len(tail)
                    actual_orig = segment[:tail_pos]
                    data_str = data_str.replace(actual_orig, revised, 1)
                    applied += 1
                    print(f"    ✓ 부분 매칭: {edit.get('reason', '')[:60]}")
                    continue

        # 3c. JSON 이스케이프 처리 (\n, \" 등)
        json_escaped_orig = orig.replace('"', '\\"').replace('\n', '\\n')
        if json_escaped_orig in data_str:
            json_escaped_revised = revised.replace('"', '\\"').replace('\n', '\\n')
            data_str = data_str.replace(json_escaped_orig, json_escaped_revised, 1)
            applied += 1
            print(f"    ✓ JSON 이스케이프 매칭: {edit.get('reason', '')[:60]}")
            continue

        print(f"    ⚠ 매칭 실패: {edit.get('reason', '')[:60]}")

    print(f"    → 총 {applied}/{len(revision_log)}개 수정 적용 완료")

    # 4. 수정된 JSON 데이터 다시 파싱
    try:
        revised_data = json.loads(data_str)
    except json.JSONDecodeError as e:
        print(f"    ⚠ 수정된 JSON 파싱 실패: {e}")
        print(f"    → 원본 데이터로 fallback")
        revised_data = data

    # 5. 수정된 JSON을 임시 파일로 저장
    tmp_dir = Path(output_path).parent
    tmp_json = tmp_dir / "_revised_data.json"
    try:
        with open(tmp_json, "w", encoding="utf-8") as f:
            json.dump(revised_data, f, ensure_ascii=False, indent=2)

        # 6. report_renderer.py 실행
        print(f"    → 렌더러 실행 중...")
        result = subprocess.run(
            [sys.executable, str(renderer_path), str(tmp_json), str(output_path)],
            capture_output=True,
            text=True,
            timeout=120,
        )

        if result.returncode == 0 and Path(output_path).exists():
            print(f"    ✓ 수정 보고서 PDF 생성 완료: {output_path}")
            # 수정된 JSON도 보관 (디버깅/추적용)
            revised_json_final = str(Path(output_path).with_suffix('.json'))
            try:
                import shutil
                shutil.copy2(str(tmp_json), revised_json_final)
                print(f"    ✓ 수정 데이터 JSON 보관: {revised_json_final}")
            except Exception:
                pass
            return True
        else:
            print(f"    ⚠ 렌더러 실행 실패 (returncode={result.returncode})")
            if result.stderr:
                print(f"       stderr: {result.stderr[:400]}")
            if result.stdout:
                print(f"       stdout: {result.stdout[:200]}")
            return False

    except subprocess.TimeoutExpired:
        print("    ⚠ 렌더러 실행 타임아웃 (120초)")
        return False
    except Exception as e:
        print(f"    ⚠ 렌더러 실행 오류: {e}")
        return False
    finally:
        if tmp_json.exists():
            try:
                tmp_json.unlink()
            except OSError:
                pass


def generate_diff_markdown(
    output_path: str,
    revision_log: list[dict],
) -> None:
    """변경 이력을 마크다운으로 저장."""
    print("  [Stage 7b] 변경 이력 문서 생성 중...")
    lines = []
    lines.append("# MindLens 보고서 수정 이력 (Revision Diff)\n")
    lines.append(f"생성일: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")

    # 우선순위별 집계
    high = [r for r in revision_log if r.get("priority") == "HIGH"]
    med = [r for r in revision_log if r.get("priority") == "MED"]
    low = [r for r in revision_log if r.get("priority") == "LOW"]

    lines.append(f"\n## 수정 통계")
    lines.append(f"- 총 변경: {len(revision_log)}건")
    lines.append(f"- HIGH: {len(high)}건 | MED: {len(med)}건 | LOW: {len(low)}건\n")

    # 변경 상세
    for priority_label, items in [("HIGH", high), ("MEDIUM", med), ("LOW", low)]:
        if not items:
            continue
        lines.append(f"\n## {priority_label} 우선순위 변경\n")
        for i, item in enumerate(items, 1):
            change_emoji = {"added": "+", "modified": "~", "deleted": "-"}.get(
                item.get("change_type", ""), "?"
            )
            lines.append(f"### {change_emoji} {item.get('section', '미분류')}")
            lines.append(f"- **변경 유형**: {item.get('change_type', '?')}")
            lines.append(f"- **수정 사유**: {item.get('reason', '?')}")
            if item.get("original"):
                lines.append(f"- **원본**: {item['original']}")
            if item.get("revised"):
                lines.append(f"- **수정**: {item['revised']}")
            lines.append("")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  → 변경 이력 MD 저장: {output_path}")


# ── 메인 파이프라인 ────────────────────────────────────────────────────────────

@dataclass
class PipelineResult:
    stage1_reviews:      list[dict]  = field(default_factory=list)
    issues:              list[dict]  = field(default_factory=list)
    debate_log:          dict        = field(default_factory=dict)
    conclusions:         dict        = field(default_factory=dict)
    stage3_reviews:      list[dict]  = field(default_factory=list)
    aggregated:          dict        = field(default_factory=dict)
    revised_text:        str         = ""
    revision_log:        list[dict]  = field(default_factory=list)
    total_debate_rounds: int         = 0
    output_pdf_path:     str         = ""
    revised_pdf_path:    str         = ""
    diff_md_path:        str         = ""


async def run_pipeline(
    pdf_path: str,
    output_dir: str = ".",
    api_key: str | None = None,
    raw_text_path: str | None = None,
    report_data_path: str | None = None,
    renderer_path: str | None = None,
) -> PipelineResult:
    """
    전체 파이프라인 실행 (v3: Issue-Based Structured Debate + JSON-based Revision).

    Args:
        pdf_path         : 분석할 보고서 PDF 경로
        output_dir       : 출력 PDF를 저장할 디렉토리
        api_key          : OpenAI API 키 (없으면 환경변수 OPENAI_API_KEY 사용)
        raw_text_path    : 인터뷰 응답 원본 텍스트 파일 경로 (선택)
        report_data_path : report_data.json 경로 (선택 — 원본 보고서 데이터 JSON)
        renderer_path    : report_renderer.py 경로 (선택 — JSON→PDF 렌더러)
    """
    client = AsyncOpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
    result = PipelineResult()

    # PDF 텍스트 추출
    print(f"\n[0] PDF 텍스트 추출: {pdf_path}")
    report_text = extract_pdf_text(pdf_path)
    print(f"    추출 완료 — {len(report_text):,}자")

    # 원본 인터뷰 텍스트 로드 (있으면)
    raw_interview_text = ""
    if raw_text_path and Path(raw_text_path).exists():
        with open(raw_text_path, "r", encoding="utf-8") as f:
            raw_interview_text = f.read()
        print(f"    원본 인터뷰 텍스트 로드 — {len(raw_interview_text):,}자 ({raw_text_path})")
    elif raw_text_path:
        print(f"    ⚠ 원본 텍스트 파일 미발견: {raw_text_path} — 보고서만으로 진행")

    # Stage 1: 독립 리뷰
    print("\n[1] 독립 리뷰 시작...")
    result.stage1_reviews = await stage1_parallel(client, report_text, raw_interview_text)

    # Stage 2a: 이슈 추출
    print("\n[2a] 이슈 추출 시작...")
    result.issues = await stage2a_extract_issues(
        client, report_text, result.stage1_reviews
    )

    # Stage 2b: 이슈별 토론
    print("\n[2b] 이슈별 토론 시작...")
    result.debate_log, result.conclusions = await stage2b_issue_debate(
        client, report_text, result.issues, result.stage1_reviews, raw_interview_text
    )

    # 총 토론 라운드 계산
    result.total_debate_rounds = sum(
        c.final_round for c in result.conclusions.values()
    )

    # Stage 3: Self-Refine (토론 결과 반영)
    print("\n[3] Self-Refine 시작 (토론 결과 반영)...")
    result.stage3_reviews = await stage3_self_refine(
        client, report_text, result.stage1_reviews, result.conclusions
    )

    # Stage 4: Aggregation (이슈 결론 반영)
    print("\n[4] Aggregation 시작 (이슈 결론 반영)...")
    result.aggregated = await stage4_aggregate(
        client, result.stage3_reviews, result.conclusions
    )

    # Stage 5: PDF 생성 (토론 과정 포함)
    print("\n[5] 리뷰 PDF 생성 (토론 과정 포함)...")
    stem = Path(pdf_path).stem
    output_path = str(Path(output_dir) / f"{stem}_review_v2.pdf")
    generate_pdf(
        output_path,
        Path(pdf_path).name,
        result.stage3_reviews,
        result.issues,
        result.debate_log,
        result.conclusions,
        result.aggregated,
    )
    result.output_pdf_path = output_path

    # 토론 프로세스 로그 저장 (내부 추적용)
    print("\n[6] 토론 프로세스 로그 저장...")
    log_json_path = str(Path(output_dir) / f"{stem}_debate_log.json")
    log_md_path = str(Path(output_dir) / f"{stem}_debate_log.md")
    save_debate_log_json(
        log_json_path,
        result.issues,
        result.debate_log,
        result.conclusions,
        result.stage1_reviews,
        result.stage3_reviews,
        result.aggregated,
    )
    save_debate_log_markdown(
        log_md_path,
        result.issues,
        result.debate_log,
        result.conclusions,
        result.stage1_reviews,
    )

    # Stage 6: 보고서 수정 (리뷰 피드백 반영)
    print("\n[7] 보고서 수정 시작 (리뷰 피드백 반영)...")
    result.revised_text, result.revision_log = await stage6_revise_report(
        client, report_text, raw_interview_text,
        result.aggregated, result.conclusions,
    )

    # Stage 7: 수정본 PDF + Diff 문서 생성
    print("\n[8] 수정 보고서 PDF + 변경 이력 생성...")
    revised_pdf_path = str(Path(output_dir) / f"{stem}_revised.pdf")
    diff_md_path = str(Path(output_dir) / f"{stem}_revision_diff.md")
    guide_pdf_path = str(Path(output_dir) / f"{stem}_revision_guide.pdf")

    # 7a: 수정 지시서 PDF (항상 생성)
    generate_revision_guide_pdf(
        guide_pdf_path,
        Path(pdf_path).name,
        result.revision_log,
    )

    # 7b: JSON 데이터 기반 수정 보고서 PDF (report_data_path + renderer_path가 있을 때)
    if report_data_path and renderer_path and Path(report_data_path).exists() and Path(renderer_path).exists():
        success = generate_revised_pdf_from_json(
            report_data_path,
            renderer_path,
            revised_pdf_path,
            result.revision_log,
        )
        if success:
            result.revised_pdf_path = revised_pdf_path
        else:
            print("    ⚠ 수정 보고서 PDF 생성 실패 — 수정 지시서를 참고하세요.")
            result.revised_pdf_path = guide_pdf_path
    else:
        print("    ℹ report_data_path/renderer_path 미제공 — 수정 지시서만 생성됩니다.")
        result.revised_pdf_path = guide_pdf_path

    # 7c: Diff 마크다운
    generate_diff_markdown(diff_md_path, result.revision_log)
    result.diff_md_path = diff_md_path

    return result


# ── CLI 진입점 ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="MindLens Multi-Agent Review Pipeline v2 (Issue-Based Structured Debate)"
    )
    parser.add_argument("pdf",             help="분석할 보고서 PDF 경로")
    parser.add_argument("--raw-text",      default=None, help="인터뷰 응답 원본 텍스트 파일 경로")
    parser.add_argument("--report-data",   default=None, help="보고서 데이터 JSON 경로 (report_data.json)")
    parser.add_argument("--renderer",      default=None, help="JSON→PDF 렌더러 경로 (report_renderer.py)")
    parser.add_argument("--out",           default=".", help="출력 디렉토리 (기본: 현재 폴더)")
    parser.add_argument("--api-key",       default=None, help="OpenAI API 키")
    args = parser.parse_args()

    result = asyncio.run(run_pipeline(
        args.pdf, args.out, args.api_key, args.raw_text,
        args.report_data, args.renderer,
    ))

    print(f"\n{'='*60}")
    print(f"완료!")
    print(f"{'='*60}")
    print(f"종합 등급: {result.aggregated.get('overall_grade', '?')}")
    consensus_count = sum(1 for c in result.conclusions.values() if c.status == "consensus")
    print(f"이슈: {len(result.issues)}개 | 합의: {consensus_count}건 | "
          f"이견: {len(result.issues) - consensus_count}건")
    print(f"\n출력 파일:")
    print(f"  1. 리뷰 보고서:  {result.output_pdf_path}")
    print(f"  2. 수정 보고서:  {result.revised_pdf_path}")
    print(f"  3. 변경 이력:    {result.diff_md_path}")
    print(f"  4. 토론 로그:    (JSON + MD)")

