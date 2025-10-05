# Multimodal Search with Image and Text

멀티모달 검색 시스템 구현 - 텍스트-이미지 및 이미지-텍스트 검색

## 프로젝트 개요

이 프로젝트는 DiskANN과 CLIP 모델을 사용하여 멀티모달 검색 시스템을 구현합니다.

### 주요 기능
- **텍스트-이미지 검색**: 텍스트 쿼리로 관련 이미지 검색
- **이미지-텍스트 검색**: 이미지 쿼리로 관련 텍스트 검색
- **웹 인터페이스**: 사용자 친화적인 검색 인터페이스

### 기술 스택
- **벡터 데이터베이스**: Milvus + DiskANN
- **임베딩 모델**: CLIP (openai/clip-vit-base-patch32)
- **웹 프레임워크**: Flask/Streamlit
- **컨테이너**: Docker

## 데이터 구조

```
data/
├── database/
│   ├── images/          # 5,000개 이미지 파일
│   ├── texts/           # 25,014개 텍스트 파일
│   ├── img_embeddings.npy    # 이미지 임베딩 (5000, 512)
│   └── txt_embeddings.npy    # 텍스트 임베딩 (25014, 512)
└── query/
    ├── images/          # 쿼리 이미지 (animal.jpg, baseball.jpg)
    └── texts/           # 쿼리 텍스트 (query1.txt, query2.txt, query3.txt)
```

## 환경 설정

### 1. Conda 환경 생성
```bash
conda create --name milvus python=3.11 -y
conda activate milvus
```

### 2. 의존성 설치
```bash
pip install "pymilvus==2.4.9" "marshmallow>=3.13,<4" "environs>=9.5,<12" "grpcio>=1.59,<2"
```

### 3. Milvus 시작
```bash
cd example
bash start.sh
```

### 4. 환경 테스트
```bash
python milvus_diskann_example.py
```

## 진행 상황

- [x] 환경 설정 (Conda, Milvus, Docker)
- [x] 기본 예제 테스트
- [ ] CLIP 모델 통합
- [ ] 멀티모달 검색 로직 구현
- [ ] 웹 인터페이스 구현
- [ ] 데모 준비

## 쿼리 데이터

### 텍스트 쿼리
1. "A man riding a bicycle on a city street."
2. "A group of people eating dinner at a table."
3. "A cat sleeping on a sofa."

### 이미지 쿼리
1. animal.jpg
2. baseball.jpg
