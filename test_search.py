"""
멀티모달 검색 시스템 테스트 스크립트
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from multimodal_search import MultimodalSearchSystem

def test_text_to_image_search():
    """텍스트-이미지 검색 테스트"""
    print("🔍 텍스트-이미지 검색 테스트 시작...")
    
    # 시스템 초기화
    search_system = MultimodalSearchSystem()
    image_collection, text_collection = search_system.setup_database()
    
    # 테스트 쿼리들
    test_queries = [
        "A man riding a bicycle on a city street",
        "A group of people eating dinner at a table", 
        "A cat sleeping on a sofa"
    ]
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n📝 쿼리 {i}: {query}")
        
        # 검색 실행
        results = search_system.search_images_by_text(query, image_collection, top_k=3)
        
        if results:
            print(f"✅ {len(results)}개의 결과를 찾았습니다:")
            for j, (image_id, distance) in enumerate(results, 1):
                image_path = search_system.get_image_path(image_id)
                print(f"  {j}. ID: {image_id}, 유사도: {distance:.4f}, 경로: {image_path}")
        else:
            print("❌ 검색 결과가 없습니다.")
    
    return search_system, image_collection, text_collection

def test_image_to_text_search():
    """이미지-텍스트 검색 테스트"""
    print("\n🔍 이미지-텍스트 검색 테스트 시작...")
    
    # 시스템 초기화
    search_system = MultimodalSearchSystem()
    image_collection, text_collection = search_system.setup_database()
    
    # 테스트 이미지들
    test_images = [
        "data/query/images/animal.jpg",
        "data/query/images/baseball.jpg"
    ]
    
    for i, image_path in enumerate(test_images, 1):
        print(f"\n📸 이미지 {i}: {image_path}")
        
        if os.path.exists(image_path):
            # 검색 실행
            results = search_system.search_texts_by_image(image_path, text_collection, top_k=3)
            
            if results:
                print(f"✅ {len(results)}개의 결과를 찾았습니다:")
                for j, (text_id, distance) in enumerate(results, 1):
                    text_content = search_system.get_text_content(text_id)
                    print(f"  {j}. ID: {text_id}, 유사도: {distance:.4f}")
                    print(f"     내용: {text_content[:100]}...")
            else:
                print("❌ 검색 결과가 없습니다.")
        else:
            print(f"❌ 이미지 파일을 찾을 수 없습니다: {image_path}")

def main():
    """메인 테스트 함수"""
    print("🚀 멀티모달 검색 시스템 테스트 시작")
    print("=" * 50)
    
    try:
        # 텍스트-이미지 검색 테스트
        test_text_to_image_search()
        
        # 이미지-텍스트 검색 테스트  
        test_image_to_text_search()
        
        print("\n" + "=" * 50)
        print("✅ 모든 테스트 완료!")
        
    except Exception as e:
        print(f"\n❌ 테스트 중 오류 발생: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
