/*
 * Jenkinsfile — MLOps CI/CD Pipeline for RAG PDF
 * ================================================
 * Stages:
 *   1. DVC Pull       — Restore versioned data (PDFs + ChromaDB cache)
 *   2. Ingest         — Run the ingestion pipeline, log to MLflow
 *   3. Evaluate       — LLM-as-a-Judge quality gate (fails build if below threshold)
 *   4. Build & Push   — Containerize and push to Docker Hub
 *   5. Deploy Staging — Roll out to K3s staging namespace
 *   6. Approval Gate  — Manual promotion
 *   7. Deploy Prod    — Roll out to K3s production namespace
 */

pipeline {
    agent any

    environment {
        DOCKER_USER     = "verventech"
        KUBE_MASTER_IP  = "192.168.1.54"
        K8S_CREDS_ID    = "k3s-kubeconfig"
        DOCKER_CREDS_ID = "docker-hub-creds"
        TAG             = "${env.BUILD_NUMBER}"
        MLFLOW_TRACKING_URI = "http://mlflow-service.mlflow.svc.cluster.local:5000"
        OLLAMA_HOST     = "http://ollama-service.default.svc.cluster.local:11434"
    }

    stages {

        stage('DVC Pull') {
            steps {
                sh '''
                    pip install dvc
                    dvc pull
                '''
            }
        }

        stage('Ingest') {
            steps {
                sh '''
                    pip install -r requirements.txt
                    python src/ingest.py
                '''
            }
        }

        stage('Evaluate (Quality Gate)') {
            steps {
                sh '''
                    python src/evaluate.py
                '''
            }
        }

        stage('Build & Push Images') {
            steps {
                script {
                    withCredentials([
                        usernamePassword(
                            credentialsId: DOCKER_CREDS_ID,
                            passwordVariable: 'PASS',
                            usernameVariable: 'USER'
                        )
                    ]) {
                        sh """
                            docker build -t ${DOCKER_USER}/rag-api:v${TAG} .
                            echo \$PASS | docker login -u \$USER --password-stdin
                            docker push ${DOCKER_USER}/rag-api:v${TAG}
                        """
                    }
                }
            }
        }

        stage('Deploy to Staging') {
            steps {
                withKubeConfig([credentialsId: K8S_CREDS_ID]) {
                    sh """
                        kubectl create namespace staging --dry-run=client -o yaml | kubectl apply -f -
                        export TAG=${TAG}
                        export NAMESPACE=staging
                        export DNS_NAME=rag-staging.verven.lab
                        export OLLAMA_HOST=${OLLAMA_HOST}
                        envsubst < k8s/deployment.yaml | kubectl apply -f -
                    """
                }
            }
        }

        stage('Approval Gate') {
            steps {
                input message: "Verify Staging at http://rag-staging.verven.lab. Promote to Production?",
                      ok: "Deploy to Production"
            }
        }

        stage('Deploy to Production') {
            steps {
                withKubeConfig([credentialsId: K8S_CREDS_ID]) {
                    sh """
                        kubectl create namespace production --dry-run=client -o yaml | kubectl apply -f -
                        export TAG=${TAG}
                        export NAMESPACE=production
                        export DNS_NAME=rag-prod.verven.lab
                        export OLLAMA_HOST=${OLLAMA_HOST}
                        envsubst < k8s/deployment.yaml | kubectl apply -f -
                    """
                }
            }
        }
    }

    post {
        failure {
            echo "Pipeline FAILED — check the Evaluate stage for quality gate violations."
        }
        success {
            echo "Pipeline PASSED — deployed to production."
        }
    }
}
