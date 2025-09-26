from flask import Flask, request, jsonify
from flask_cors import CORS
from flask_restx import Api, Resource, fields
from flask import Flask, request
from flask_cors import CORS
from flask_restx import Api, Resource, fields
import joblib
from konlpy.tag import Okt
import re
import os
from PIL import Image
import pytesseract
import requests
from urllib.parse import quote
from dotenv import load_dotenv
from werkzeug.datastructures import FileStorage

# .env 파일에서 환경 변수 로드
load_dotenv()
API_KEY = os.getenv("API_KEY")

# Tesseract 실행 파일 경로 설정 (Windows 사용자만 필요)
try:
    pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
except Exception as e:
    print(f"Warning: Tesseract path might not be correctly set. {e}")

app = Flask(__name__)
CORS(app)

api = Api(app, version='1.0', title='AI 헬스케어 API',
          description='증상 분석 및 처방전 정보 추출 API')

# --- 여기서는 기존 코드 (진료과 예측)를 생략합니다. ---
# ... (symptom_model 및 predict 네임스페이스) ...
ns_predict = api.namespace('predict', description='증상 기반 진료과 예측')
symptom_model = ns_predict.model('SymptomRequest', {
    'symptoms': fields.String(required=True, description='환자의 증상 텍스트'),
})
# --- 처방전 분석 API 엔드포인트 ---
ns_drug = api.namespace('drug_info', description='처방전 이미지 분석')

# Flask-RestX가 파일 업로드를 인식하도록 파서 정의
upload_parser = api.parser()
upload_parser.add_argument('file', location='files',
                           type=FileStorage, required=True,
                           help='JPG, PNG 이미지 파일')

# --- 기존 AI 모델 및 벡터화기 로드 ---
try:
    model = joblib.load('medical_department_model.pkl')
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
    le_department = joblib.load('department_label_encoder.pkl')
    okt = Okt()
    print("AI 모델과 벡터화기가 성공적으로 로드되었습니다.")
except FileNotFoundError:
    print("오류: AI 모델 파일이 없습니다. 'train_separate_models.py'를 먼저 실행하세요.")
    exit()

# --- 불용어 리스트 정의 ---
stopwords = ['좀', '요', '가', '이', '은', '는', '으로', '와', '과', '에', '을', '를', '도', '고', '다', '아요', '어요']


# --- 텍스트 전처리 함수 (모델 학습 시와 동일해야 함) ---
def preprocess_text(text):
    text = re.sub(r'[^가-힣\s]', '', text)
    tokens = okt.morphs(text, stem=True)
    filtered_tokens = [word for word in tokens if not word in stopwords and len(word) > 1]
    return ' '.join(filtered_tokens)

# --- 진료과 예측 API 엔드포인트 ---
@ns_predict.route('/')
class Predict(Resource):
    @ns_predict.doc(body=symptom_model, summary='증상을 바탕으로 진료과를 예측합니다.')
    @ns_predict.response(200, '성공')
    @ns_predict.response(400, '잘못된 요청')
    def post(self):
        try:
            data = ns_predict.payload
            symptom_text = data['symptoms']

            preprocessed_symptoms = preprocess_text(symptom_text)

            if not preprocessed_symptoms:
                return {'recommended_department': '증상을 명확히 말씀해주세요.'}, 400

            symptoms_vectorized = vectorizer.transform([preprocessed_symptoms])
            predicted_encoded = model.predict(symptoms_vectorized)[0]
            predicted_department = le_department.inverse_transform([int(predicted_encoded)])[0]

            print(f"입력 증상: {symptom_text}")
            print(f"추천 진료과: {predicted_department}")

            response = { 'recommended_department': predicted_department }
            return response, 200

        except Exception as e:
            print(f"서버 오류 발생: {e}")
            return {'error': str(e)}, 500


@ns_drug.route('/')
class DrugInfo(Resource):
    @ns_drug.expect(upload_parser)
    @ns_drug.doc(summary='처방전 이미지를 분석하여 약 정보를 추출합니다.')
    def post(self):
        try:
            # Flask-RestX 파서를 통해 파일 객체 가져오기
            uploaded_file = request.files.get('file')

            if not uploaded_file or uploaded_file.filename == '':
                return {'error': '파일이 요청에 포함되지 않았습니다.'}, 400

            # 파일 확장자 검사 (보안 강화)
            allowed_extensions = {'png', 'jpg', 'jpeg'}
            if '.' not in uploaded_file.filename or uploaded_file.filename.rsplit('.', 1)[
                1].lower() not in allowed_extensions:
                return {'error': '허용되지 않는 파일 형식입니다.'}, 400

            # 임시 파일로 저장
            temp_path = os.path.join(os.getcwd(), 'temp_image.png')
            print(temp_path)
            uploaded_file.save(temp_path)

            # OCR로 텍스트 추출
            ocr_text = extract_text_from_image(temp_path)
            os.remove(temp_path)  # 파일 분석 후 바로 삭제

            if "오류 발생" in ocr_text:
                return {'error': ocr_text}, 500

            # 텍스트에서 약 이름 추출
            drug_name = extract_medicine_name(ocr_text)

            if not drug_name or drug_name == "약 이름 추출 실패":
                return {'error': '처방전에서 약 이름을 찾을 수 없습니다. 사진을 더 선명하게 찍어주세요.'}, 400

            # 공공데이터포털 API 호출
            drug_data = get_drug_info(drug_name)

            if isinstance(drug_data, str) and "오류" in drug_data:
                return {'error': drug_data}, 500

            return drug_data, 200

        except Exception as e:
            print(f"이미지 처리 중 서버 오류 발생: {e}")
            return {'error': '서버에서 알 수 없는 오류가 발생했습니다.'}, 500


# --- 기존 유틸리티 함수들 ---
def extract_text_from_image(image_path):
    try:
        img = Image.open(image_path)
        text = pytesseract.image_to_string(img, lang='kor+eng')
        return text
    except Exception as e:
        return f"오류 발생: {e}"


def extract_medicine_name(text):
    pattern = re.compile(r'[가-힣\s]+(?:정|캡슐|시럽|액|크림)\s*\d+m?g?', re.IGNORECASE)
    match = pattern.search(text)
    if match:
        extracted_name = match.group(0).strip()
        extracted_name = extracted_name.replace(" ", "")
        if 'mg' in extracted_name:
            return extracted_name.replace('mg', '밀리그램')
        return extracted_name
    return "약 이름 추출 실패"


def get_drug_info(drug_name):
    base_url = "http://apis.data.go.kr/1471000/DrbEasyDrugInfoService/getDrbEasyDrugList"
    encoded_drug_name = quote(drug_name)
    print(drug_name)
    # API 키를 환경 변수에서 가져오기
    api_key = os.getenv("API_KEY")
    print(api_key)
    if not api_key:
        return "API 키가 설정되지 않았습니다."

    full_url = (
        f"{base_url}?"
        f"ServiceKey={api_key}"
        f"&itemName={encoded_drug_name}"
        f"&pageNo=1"
        f"&numOfRows=10"
        f"&type=json"
    )
    print(full_url)
    try:
        response = requests.get(full_url)
        if response.status_code == 200:
            data = response.json()
            if 'body' in data and 'items' in data['body'] and data['body']['items']:
                first_item = data['body']['items'][0]
                return {
                    "약 이름": first_item.get('itemName'),
                    "주요 효능": first_item.get('efcyQesitm'),
                    "부작용": first_item.get('seQesitm')
                }
            else:
                return "검색 결과가 없습니다."
        else:
            return f"API 호출 실패: 상태 코드 {response.status_code}"
    except requests.exceptions.RequestException:
        return "요청 오류 발생"


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)