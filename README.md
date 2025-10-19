# Multimodal Search System
> CLIP + Milvus + DiskANN을 활용한 고성능 멀티모달 검색 시스템

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.25+-green.svg)](https://streamlit.io)
[![Milvus](https://img.shields.io/badge/Milvus-2.4.9-orange.svg)](https://milvus.io)

## 프로젝트 개요

이 프로젝트는 텍스트와 이미지 간의 양방향 검색을 지원하는 멀티모달 검색 시스템입니다. 최신 AI 기술인 OpenAI의 CLIP 모델을 활용하여 텍스트와 이미지를 동일한 벡터 공간에 임베딩하고, Milvus 벡터 데이터베이스와 DiskANN 인덱스를 통해 고성능 유사도 검색을 구현했습니다. 실제 서비스에 적용 가능한 수준의 성능과 확장성을 목표로 개발되었습니다.

### 주요 기능

- **양방향 멀티모달 검색**
  - **텍스트 → 이미지**: 자연어 쿼리로 관련 이미지 검색
  - **이미지 → 텍스트**: 이미지 쿼리로 관련 텍스트 검색
- **고성능 벡터 검색**: DiskANN 인덱스로 빠른 유사도 검색
- **직관적인 웹 인터페이스**: Streamlit 기반 사용자 친화적 UI
- **대규모 데이터 처리**: 5,000개 이미지 + 25,014개 텍스트 지원

### 기술 스택

| 기술 | 버전 | 용도 |
|------|------|------|
| **CLIP** | openai/clip-vit-base-patch32 | 멀티모달 임베딩 생성 |
| **Milvus** | 2.4.9 | 벡터 데이터베이스 |
| **DiskANN** | - | 고성능 벡터 인덱싱 |
| **PyTorch** | 2.0+ | 딥러닝 프레임워크 |
| **Streamlit** | 1.25+ | 웹 인터페이스 |
| **Transformers** | 4.30+ | CLIP 모델 로딩 |

## 시스템 아키텍처

```
사용자 입력 → 검색 타입 선택 → CLIP 인코더 → 임베딩 벡터 → Milvus + DiskANN → 유사도 검색 → 검색 결과 → Streamlit UI
```

## 프로젝트 구조

```
multimodal-search/
├── multimodal_search.py      # 메인 검색 시스템
├── test_search.py            # 테스트 스크립트
├── requirements.txt          # 의존성 목록
├── README.md                 # 프로젝트 문서
├── milvus-setup/             # Milvus 서버 설정
│   ├── start.sh              # 서버 시작 스크립트
│   └── milvus_diskann_example.py # 예제 코드
└── data/
    ├── database/
    │   ├── images/           # 5,000개 이미지 파일
    │   ├── texts/            # 25,014개 텍스트 파일
    │   ├── img_embeddings.npy # 이미지 임베딩 (5000, 512)
    │   └── txt_embeddings.npy # 텍스트 임베딩 (25014, 512)
    └── query/
        ├── images/           # 쿼리 이미지
        └── texts/            # 쿼리 텍스트
```

## 빠른 시작

### 1. 환경 설정

```bash
# Conda 환경 생성
conda create --name multimodal-search python=3.11 -y
conda activate multimodal-search

# 의존성 설치
pip install -r requirements.txt
```

### 2. Milvus 서버 시작

```bash
cd milvus-setup
bash start.sh
```

### 3. 시스템 실행

```bash
# 웹 인터페이스 실행
streamlit run multimodal_search.py

# 또는 테스트 스크립트 실행
python test_search.py
```

## 사용 예시

### 텍스트 → 이미지 검색

```python
from multimodal_search import MultimodalSearchSystem

# 시스템 초기화
search_system = MultimodalSearchSystem()
image_collection, _ = search_system.setup_database()

# 텍스트 쿼리로 이미지 검색
results = search_system.search_images_by_text(
    "A cat sleeping on a sofa", 
    image_collection, 
    top_k=3
)

# 결과 출력
for image_id, similarity in results:
    print(f"Image ID: {image_id}, Similarity: {similarity:.4f}")
```

### 이미지 → 텍스트 검색

```python
# 이미지 쿼리로 텍스트 검색
results = search_system.search_texts_by_image(
    "path/to/query_image.jpg",
    text_collection,
    top_k=3
)

# 결과 출력
for text_id, similarity in results:
    text_content = search_system.get_text_content(text_id)
    print(f"Text ID: {text_id}, Similarity: {similarity:.4f}")
    print(f"Content: {text_content}")
```

## 핵심 구현 사항

### 1. CLIP 모델 통합
- **모델**: `openai/clip-vit-base-patch32`
- **임베딩 차원**: 512차원
- **정규화**: L2 정규화로 코사인 유사도 최적화

### 2. Milvus + DiskANN 최적화
- **인덱스 타입**: DiskANN (고성능 근사 최근접 이웃)
- **거리 메트릭**: Inner Product (내적)
- **검색 파라미터**: `search_list=64`로 정확도-속도 균형

### 3. 스트리밍 웹 인터페이스
- **실시간 검색**: 업로드 즉시 결과 표시
- **양방향 검색**: 텍스트↔이미지 검색 지원
- **반응형 UI**: 모바일 친화적 디자인

## 성능 지표

| 메트릭 | 값 |
|--------|-----|
| **데이터셋 크기** | 5,000 이미지 + 25,014 텍스트 |
| **임베딩 차원** | 512차원 |
| **검색 속도** | < 100ms (평균) |
| **정확도** | Top-3 검색에서 높은 관련성 |

## 테스트 쿼리

### 텍스트 쿼리 예시
- "A man riding a bicycle on a city street"
- "A group of people eating dinner at a table"
- "A cat sleeping on a sofa"

### 이미지 쿼리 예시
- `animal.jpg` - 동물 관련 이미지
- `baseball.jpg` - 야구 관련 이미지

## 개발 환경

- **Python**: 3.11+
- **CUDA**: 지원 (GPU 가속)
- **메모리**: 최소 8GB RAM 권장
- **저장공간**: 최소 2GB 여유 공간

## 개발 과정 및 학습 내용

이 프로젝트를 통해 다음과 같은 기술적 도전과 해결 과정을 경험했습니다:

### 기술적 도전
- **멀티모달 임베딩**: CLIP 모델을 활용한 텍스트-이미지 공통 벡터 공간 구축
- **대규모 벡터 검색**: 30,000개 이상의 임베딩에 대한 실시간 검색 최적화
- **인덱싱 전략**: DiskANN 인덱스를 통한 검색 성능과 정확도 균형점 찾기
- **웹 인터페이스**: Streamlit을 활용한 직관적인 사용자 경험 설계

### 성능 최적화
- **GPU 활용**: CUDA를 통한 CLIP 모델 추론 가속화
- **메모리 관리**: 대용량 임베딩 데이터의 효율적 로딩 및 캐싱
- **검색 파라미터 튜닝**: search_list 값을 통한 정확도-속도 트레이드오프 최적화

## 향후 개선 계획

- [ ] **다국어 지원**: 한국어, 일본어 등 추가 언어 지원
- [ ] **실시간 인덱싱**: 새로운 데이터 실시간 추가 기능
- [ ] **검색 필터링**: 카테고리, 날짜 등 메타데이터 필터
- [ ] **API 서버**: RESTful API 엔드포인트 제공
- [ ] **성능 최적화**: 배치 처리 및 캐싱 시스템
- [ ] **클라우드 배포**: AWS/GCP를 통한 확장 가능한 서비스 구축

## 기여하기

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 라이선스

이 프로젝트는 MIT 라이선스 하에 배포됩니다. 자세한 내용은 `LICENSE` 파일을 참조하세요.

## 연락처

프로젝트에 대한 문의사항이나 제안사항이 있으시면 언제든지 연락주세요!
