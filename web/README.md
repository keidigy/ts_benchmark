# 내부 EC2 웹 배포 묶음

이 묶음은 React/Vite 소스, `package-lock.json`, Nginx 설정, S3 결과 동기화
스크립트를 담는다. Python 추론 패키지는 필요 없다. Python 표준 라이브러리와
AWS CLI, Node.js/npm, Nginx가 필요하다. `package.json`과 잠금 파일이 npm
패키지 요구사항이다.

1. `npm ci && npm run build`
2. `deploy.sample.json`을 `deploy.json`으로 복사하고 비공개 S3 웹 결과 경로와
   게시할 데이터셋 ID들을 적는다.
3. `python3 site_sync.py --config deploy.json --dist dist`
4. 완성된 `dist/`를 Nginx가 읽는 릴리스 디렉터리로 복사하고 `current` 링크를
   새 릴리스로 전환한다. `nginx.conf`는 내부 ALB가 앞에서 HTTPS를 종료하고
   EC2의 8080 포트로 전달하는 예시다.

웹 EC2 역할에는 웹 결과 S3 경로에 대한 읽기 권한만 준다. 원본 데이터,
HF 가중치, 전체 Parquet을 웹 서버로 동기화하지 않는다. 사설망이라면 ECR과
별개로 npm 패키지 반입 또는 내부 npm 미러가 필요하다.
