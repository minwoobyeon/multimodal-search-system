"""
멀티모달 검색 시스템
텍스트-이미지 및 이미지-텍스트 검색을 위한 CLIP + Milvus + DiskANN 구현
"""

import numpy as np
import os
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel
from pymilvus import connections, FieldSchema, CollectionSchema, DataType, Collection, utility
import streamlit as st
from typing import List, Tuple

class MultimodalSearchSystem:
    def __init__(self):
        """멀티모달 검색 시스템 초기화"""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.embedding_dim = 512
        
        # CLIP 모델 로드
        self.model_name = "openai/clip-vit-base-patch32"
        self.model = CLIPModel.from_pretrained(self.model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(self.model_name)
        
        # Milvus 연결
        self.connect_milvus()
        
        # 컬렉션 설정
        self.image_collection_name = "image_embeddings"
        self.text_collection_name = "text_embeddings"
        
        # 데이터 경로
        self.data_dir = "data"
        self.image_embeddings_path = os.path.join(self.data_dir, "database", "img_embeddings.npy")
        self.text_embeddings_path = os.path.join(self.data_dir, "database", "txt_embeddings.npy")
        self.images_dir = os.path.join(self.data_dir, "database", "images")
        self.texts_dir = os.path.join(self.data_dir, "database", "texts")
        
    def connect_milvus(self):
        """Milvus 데이터베이스 연결"""
        try:
            connections.connect("default", host="localhost", port="19530")
            print("✅ Milvus 연결 성공")
        except Exception as e:
            print(f"❌ Milvus 연결 실패: {e}")
            raise
    
    def create_collection_schema(self, collection_name: str) -> CollectionSchema:
        """컬렉션 스키마 생성"""
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=False),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.embedding_dim)
        ]
        schema = CollectionSchema(fields, f"{collection_name} collection")
        return schema
    
    def setup_image_collection(self):
        """이미지 임베딩 컬렉션 설정"""
        # 기존 컬렉션 삭제 (있다면)
        if utility.has_collection(self.image_collection_name):
            utility.drop_collection(self.image_collection_name)
        
        # 새 컬렉션 생성
        schema = self.create_collection_schema(self.image_collection_name)
        collection = Collection(self.image_collection_name, schema)
        
        # DiskANN 인덱스 생성 (내적 유사도 사용)
        collection.create_index(
            field_name="embedding",
            index_params={
                "index_type": "DISKANN",
                "metric_type": "IP",  # Inner Product (내적)
                "params": {}
            }
        )
        
        return collection
    
    def setup_text_collection(self):
        """텍스트 임베딩 컬렉션 설정"""
        # 기존 컬렉션 삭제 (있다면)
        if utility.has_collection(self.text_collection_name):
            utility.drop_collection(self.text_collection_name)
        
        # 새 컬렉션 생성
        schema = self.create_collection_schema(self.text_collection_name)
        collection = Collection(self.text_collection_name, schema)
        
        # DiskANN 인덱스 생성 (내적 유사도 사용)
        collection.create_index(
            field_name="embedding",
            index_params={
                "index_type": "DISKANN",
                "metric_type": "IP",  # Inner Product (내적)
                "params": {}
            }
        )
        
        return collection
    
    def load_embeddings(self, embeddings_path: str) -> np.ndarray:
        """임베딩 파일 로드"""
        try:
            embeddings = np.load(embeddings_path)
            print(f"✅ 임베딩 로드 성공: {embeddings.shape}")
            return embeddings
        except Exception as e:
            print(f"❌ 임베딩 로드 실패: {e}")
            raise
    
    def insert_embeddings(self, collection: Collection, embeddings: np.ndarray, data_type: str):
        """임베딩을 Milvus에 삽입"""
        try:
            # ID 생성 (0부터 시작)
            ids = list(range(len(embeddings)))
            
            # 임베딩을 리스트로 변환
            embedding_list = embeddings.tolist()
            
            # 데이터 삽입
            collection.insert([ids, embedding_list])
            collection.flush()
            
            print(f"✅ {data_type} 임베딩 삽입 완료: {len(embeddings)}개")
            
        except Exception as e:
            print(f"❌ {data_type} 임베딩 삽입 실패: {e}")
            raise
    
    def setup_database(self):
        """데이터베이스 설정 및 데이터 로드"""
        print("🚀 데이터베이스 설정 시작...")
        
        # 이미지 컬렉션 설정
        print("📸 이미지 컬렉션 설정 중...")
        image_collection = self.setup_image_collection()
        
        # 텍스트 컬렉션 설정
        print("📝 텍스트 컬렉션 설정 중...")
        text_collection = self.setup_text_collection()
        
        # 임베딩 로드 및 삽입
        print("📊 임베딩 데이터 로드 중...")
        image_embeddings = self.load_embeddings(self.image_embeddings_path)
        text_embeddings = self.load_embeddings(self.text_embeddings_path)
        
        # 이미지 임베딩 삽입
        print("📸 이미지 임베딩 삽입 중...")
        self.insert_embeddings(image_collection, image_embeddings, "이미지")
        
        # 텍스트 임베딩 삽입
        print("📝 텍스트 임베딩 삽입 중...")
        self.insert_embeddings(text_collection, text_embeddings, "텍스트")
        
        # 컬렉션 로드
        print("🔄 컬렉션 로드 중...")
        image_collection.load()
        text_collection.load()
        
        print("✅ 데이터베이스 설정 완료!")
        return image_collection, text_collection
    
    def encode_text(self, text: str) -> np.ndarray:
        """텍스트를 임베딩으로 인코딩"""
        try:
            inputs = self.processor(text=text, return_tensors="pt", padding=True, truncation=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                text_features = self.model.get_text_features(**inputs)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            
            return text_features.cpu().numpy().flatten()
        except Exception as e:
            print(f"❌ 텍스트 인코딩 실패: {e}")
            raise
    
    def encode_image(self, image_path: str) -> np.ndarray:
        """이미지를 임베딩으로 인코딩"""
        try:
            # 이미지 로드 및 전처리
            image = Image.open(image_path).convert("RGB")
            inputs = self.processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                image_features = self.model.get_image_features(**inputs)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            
            return image_features.cpu().numpy().flatten()
        except Exception as e:
            print(f"❌ 이미지 인코딩 실패: {e}")
            raise
    
    def search_images_by_text(self, text: str, collection: Collection, top_k: int = 3) -> List[Tuple[int, float]]:
        """텍스트로 이미지 검색"""
        try:
            # 텍스트 임베딩 생성
            query_embedding = self.encode_text(text)
            
            # 검색 실행
            search_params = {"search_list": 64}
            results = collection.search(
                data=[query_embedding.tolist()],
                anns_field="embedding",
                param=search_params,
                limit=top_k,
                output_fields=[]
            )
            
            # 결과 반환 (ID, 거리) - results[0]를 리스트로 변환
            return [(hit.id, hit.distance) for hit in list(results[0])]
            
        except Exception as e:
            print(f"❌ 텍스트-이미지 검색 실패: {e}")
            return []
    
    def search_texts_by_image(self, image_path: str, collection: Collection, top_k: int = 3) -> List[Tuple[int, float]]:
        """이미지로 텍스트 검색"""
        try:
            # 이미지 임베딩 생성
            query_embedding = self.encode_image(image_path)
            
            # 검색 실행
            search_params = {"search_list": 64}
            results = collection.search(
                data=[query_embedding.tolist()],
                anns_field="embedding",
                param=search_params,
                limit=top_k,
                output_fields=[]
            )
            
            # 결과 반환 (ID, 거리) - results[0]를 리스트로 변환
            return [(hit.id, hit.distance) for hit in list(results[0])]
            
        except Exception as e:
            print(f"❌ 이미지-텍스트 검색 실패: {e}")
            return []
    
    def get_image_path(self, image_id: int) -> str:
        """이미지 ID로 파일 경로 반환"""
        return os.path.join(self.images_dir, f"{image_id:06d}.jpg")
    
    def get_text_content(self, text_id: int) -> str:
        """텍스트 ID로 파일 내용 반환"""
        try:
            text_path = os.path.join(self.texts_dir, f"{text_id:06d}.txt")
            with open(text_path, 'r', encoding='utf-8') as f:
                return f.read().strip()
        except Exception as e:
            print(f"❌ 텍스트 파일 읽기 실패: {e}")
            return ""

def main():
    """메인 함수 - Streamlit 웹 인터페이스"""
    st.set_page_config(
        page_title="멀티모달 검색 시스템",
        page_icon="🔍",
        layout="wide"
    )
    
    st.title("🔍 멀티모달 검색 시스템")
    st.markdown("**CLIP + Milvus + DiskANN**을 사용한 텍스트-이미지 및 이미지-텍스트 검색")
    
    # 시스템 초기화
    if 'search_system' not in st.session_state:
        with st.spinner("시스템 초기화 중..."):
            try:
                st.session_state.search_system = MultimodalSearchSystem()
                st.session_state.image_collection, st.session_state.text_collection = st.session_state.search_system.setup_database()
                st.success("✅ 시스템 초기화 완료!")
            except Exception as e:
                st.error(f"❌ 시스템 초기화 실패: {e}")
                st.stop()
    
    # 검색 타입 선택
    search_type = st.selectbox(
        "검색 타입을 선택하세요:",
        ["텍스트 → 이미지", "이미지 → 텍스트"]
    )
    
    if search_type == "텍스트 → 이미지":
        st.subheader("📝 텍스트로 이미지 검색")
        
        # 텍스트 입력
        text_query = st.text_area(
            "검색할 텍스트를 입력하세요:",
            placeholder="예: A cat sleeping on a sofa",
            height=100
        )
        
        if st.button("🔍 검색", type="primary"):
            if text_query.strip():
                with st.spinner("검색 중..."):
                    results = st.session_state.search_system.search_images_by_text(
                        text_query, 
                        st.session_state.image_collection, 
                        top_k=3
                    )
                
                if results:
                    st.success(f"✅ {len(results)}개의 결과를 찾았습니다!")
                    
                    # 결과 표시
                    cols = st.columns(3)
                    for i, (image_id, distance) in enumerate(results):
                        with cols[i]:
                            image_path = st.session_state.search_system.get_image_path(image_id)
                            if os.path.exists(image_path):
                                st.image(image_path, caption=f"ID: {image_id}, 유사도: {distance:.4f}")
                            else:
                                st.error(f"이미지 파일을 찾을 수 없습니다: {image_path}")
                else:
                    st.warning("검색 결과가 없습니다.")
            else:
                st.warning("텍스트를 입력해주세요.")
    
    else:  # 이미지 → 텍스트
        st.subheader("📸 이미지로 텍스트 검색")
        
        # 이미지 업로드
        uploaded_file = st.file_uploader(
            "검색할 이미지를 업로드하세요:",
            type=['jpg', 'jpeg', 'png']
        )
        
        if uploaded_file is not None:
            # 업로드된 이미지 표시
            st.image(uploaded_file, caption="업로드된 이미지", use_column_width=True)
            
            if st.button("🔍 검색", type="primary"):
                # 임시 파일로 저장
                temp_path = f"temp_{uploaded_file.name}"
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                try:
                    with st.spinner("검색 중..."):
                        results = st.session_state.search_system.search_texts_by_image(
                            temp_path,
                            st.session_state.text_collection,
                            top_k=3
                        )
                    
                    if results:
                        st.success(f"✅ {len(results)}개의 결과를 찾았습니다!")
                        
                        # 결과 표시
                        for i, (text_id, distance) in enumerate(results):
                            text_content = st.session_state.search_system.get_text_content(text_id)
                            st.write(f"**결과 {i+1}** (ID: {text_id}, 유사도: {distance:.4f})")
                            st.write(text_content)
                            st.divider()
                    else:
                        st.warning("검색 결과가 없습니다.")
                
                finally:
                    # 임시 파일 삭제
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
    
    # 쿼리 예제
    st.sidebar.markdown("## 📋 쿼리 예제")
    st.sidebar.markdown("### 텍스트 쿼리:")
    st.sidebar.markdown("- A man riding a bicycle on a city street")
    st.sidebar.markdown("- A group of people eating dinner at a table")
    st.sidebar.markdown("- A cat sleeping on a sofa")
    
    st.sidebar.markdown("### 이미지 쿼리:")
    st.sidebar.markdown("- animal.jpg")
    st.sidebar.markdown("- baseball.jpg")

if __name__ == "__main__":
    main()
