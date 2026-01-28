import csv
import requests
import numpy as np
import os
from flask import Flask, request, jsonify
from flask_cors import CORS
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from datetime import datetime

# ==========================================
# [설정] 환경에 맞게 수정하세요
# ==========================================
# 1. Ollama 모델명 (설치된 모델: gemma3:4b, llama3, mistral 등)
MODEL_NAME = 'gemma3:4b'

# 2. Ollama API URL
OLLAMA_API_URL = "http://localhost:11434/api/chat"

# 3. 데이터 경로 (app.py 기준 상대 경로)
CSV_PATH = "../data/csv/ChatbotData.csv"
FAILURE_LOG_PATH = "../data/text/failed_qa_log.txt"

app = Flask(__name__)
CORS(app)  # React(3000) <-> Flask(5000) 직접 통신 시 필요 (Proxy 사용 시에도 안전장치)

# ==========================================
# [전역 변수] 메모리에 지식 데이터 로드
# ==========================================
documents = []       # CSV 데이터 (질문/답변 딕셔너리 리스트)
vectorizer = None    # TF-IDF 벡터화 객체
doc_vectors = None   # 학습된 문서 벡터 행렬

def normalize_korean_text(text: str) -> str:
    """텍스트 정규화: 불필요한 공백 제거"""
    if not text:
        return ""
    return " ".join(text.strip().split())

def load_documents():
    """CSV 파일을 읽어 메모리에 적재"""
    global documents
    documents = []

    if not os.path.exists(CSV_PATH):
        print(f"[ERROR] 데이터 파일을 찾을 수 없습니다: {os.path.abspath(CSV_PATH)}")
        return

    try:
        with open(CSV_PATH, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                # CSV 헤더가 question, answer라고 가정
                if 'question' in row and 'answer' in row:
                    documents.append({
                        "question": row['question'],
                        "answer": row['answer'],
                        "norm_q": normalize_korean_text(row['question'])
                    })
        print(f"[INFO] {len(documents)}개의 지식 데이터를 로드했습니다.")
    except Exception as e:
        print(f"[ERROR] CSV 로드 중 오류 발생: {e}")

def train_vectorizer():
    """TF-IDF 벡터화 모델 학습 (검색 엔진 초기화)"""
    global vectorizer, doc_vectors
    if not documents:
        return

    questions = [d['norm_q'] for d in documents]
    vectorizer = TfidfVectorizer()
    doc_vectors = vectorizer.fit_transform(questions)
    print("[INFO] TF-IDF 벡터화 학습 완료")

def build_context_text(user_query: str) -> str:
    """사용자 질문과 유사한 CSV 데이터를 찾아 문맥(Context) 생성"""
    if not vectorizer or not documents:
        return ""

    norm_query = normalize_korean_text(user_query)

    # 1. 사용자 질문 벡터화
    query_vec = vectorizer.transform([norm_query])

    # 2. 코사인 유사도 계산
    similarities = cosine_similarity(query_vec, doc_vectors).flatten()

    # 3. 상위 K개 문서 추출 (Threshold 0.1 이상)
    top_k = 3
    top_indices = similarities.argsort()[-top_k:][::-1]

    results = []
    for idx in top_indices:
        score = similarities[idx]
        if score > 0.1: # 유사도가 너무 낮으면 무시
            doc = documents[idx]
            results.append(f"- 관련 지식 Q: {doc['question']}\n- 관련 지식 A: {doc['answer']}")

    if not results:
        return "관련된 내부 지식 데이터가 없습니다. 일반적인 지식으로 답변하세요."

    return "\n\n".join(results)

def ask_ollama(user_message, context_text):
    """Ollama LLM에게 페르소나를 부여하여 답변 생성"""

    # [핵심] 채용 공고 작성 전문가 프롬프트
    system_prompt = f"""
    당신은 10년 차 'IT 전문 채용 컨설턴트'이자 인사 담당자입니다.
    사용자의 요청을 듣고, 아래 제공된 [관련 지식]을 참고하여 전문적이고 매력적인 '채용 공고'를 작성하거나 조언을 제공해야 합니다.

    [관련 지식 (RAG Context)]:
    {context_text}

    [작성 가이드라인]:
    1. 사용자가 "공고 써줘" 등의 요청을 하면, 반드시 아래 포맷으로 구조화하여 출력하세요.
       ----------------------------------------------------
       📢 공고 제목: [경력/신입] {user_message} (예시)
       
       📝 주요 업무 (Responsibilities)
        - (관련 지식의 내용을 포함하여 구체적으로 작성)
       
       🎯 자격 요건 (Requirements)
        - (기술 스택, 필수 경험 등)
       
       🌟 우대 사항 (Preferred Qualifications)
        - (가산점 요인)
       ----------------------------------------------------
    2. 단순히 기술 스택을 묻는 질문이라면, 핵심만 간결하게 답변하세요.
    3. 말투는 "해요"체 보다는 "합니다"체의 정중하고 신뢰감 있는 톤을 유지하세요.
    4. 지식 데이터에 없는 내용은 당신의 일반적인 채용 지식을 활용하여 자연스럽게 보완하세요.
    """

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ],
        "stream": False,
        "temperature": 0.7  # 창의성과 정확성의 균형
    }

    try:
        response = requests.post(OLLAMA_API_URL, json=payload)
        response.raise_for_status() # HTTP 에러 체크
        result = response.json()
        return result['message']['content']
    except Exception as e:
        print(f"[ERROR] LLM 호출 실패: {e}")
        return "죄송합니다. AI 모델 서버에 연결할 수 없습니다. (Ollama 실행 여부를 확인해주세요)"

def log_failed_question(question):
    """답변 실패 시 로그 저장 (추후 데이터 보강용)"""
    try:
        os.makedirs(os.path.dirname(FAILURE_LOG_PATH), exist_ok=True)
        with open(FAILURE_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(f"{datetime.now()} | {question}\n")
    except Exception as e:
        print(f"[WARN] 로그 저장 실패: {e}")

# ==========================================
# [API Route]
# ==========================================
@app.route('/api/chatbot/ask', methods=['POST'])
def chat():
    data = request.get_json(silent=True) or {}
    user_message = data.get("message", "").strip()

    print(f"[USER REQUEST] {user_message}")

    if not user_message:
        return jsonify({"answer": "메시지를 입력해주세요."}), 400

    # 1. RAG: 문맥 검색
    context = build_context_text(user_message)
    print(f"[RAG CONTEXT] {context[:100]}...") # 로그 확인용

    # 2. LLM: 답변 생성
    answer = ask_ollama(user_message, context)

    # 3. 실패 케이스 로깅 (예: 답변이 너무 짧거나 모른다고 할 경우)
    if "죄송합니다" in answer and len(answer) < 30:
        log_failed_question(user_message)

    return jsonify({"answer": answer})

if __name__ == '__main__':
    # 서버 시작 전 데이터 로드 및 학습
    load_documents()
    train_vectorizer()

    # Flask 서버 실행
    app.run(host='0.0.0.0', port=5000, debug=True)