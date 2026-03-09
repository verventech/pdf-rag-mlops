pipeline {
    agent any
    environment {
        DOCKER_USER = "verventech"
        KUBE_MASTER_IP = "192.168.1.54"
        K8S_CREDS_ID = "k3s-kubeconfig"
        DOCKER_CREDS_ID = "docker-hub-creds"
        TAG = "${env.BUILD_NUMBER}"
        GROQ_API_KEY = credentials('groq-api-key-id') 
    }

    stages {
        stage('Build & Push Images') {
            steps {
                script {
                    withCredentials([usernamePassword(credentialsId: DOCKER_CREDS_ID, passwordVariable: 'PASS', usernameVariable: 'USER')]) {
                        sh "docker build -t ${DOCKER_USER}/rag-backend:v${TAG} ./backend-api"
                        sh "docker build -t ${DOCKER_USER}/rag-frontend:v${TAG} ./frontend-ui"
                        sh "echo \$PASS | docker login -u \$USER --password-stdin"
                        sh "docker push ${DOCKER_USER}/rag-backend:v${TAG}"
                        sh "docker push ${DOCKER_USER}/rag-frontend:v${TAG}"
                    }
                }
            }
        }

        stage('Deploy to Staging') {
            steps {
                withKubeConfig([credentialsId: K8S_CREDS_ID]) {
                    sh "kubectl create namespace staging --dry-run=client -o yaml | kubectl apply -f -"
                    
                    // Use 'envsubst' to inject variables into your YAML files
                    sh """
                        export TAG=${TAG}
                        export GROQ_API_KEY=${GROQ_API_KEY}
                        export NAMESPACE=staging
                        export DNS_NAME=rag-staging.verven.lab
                        envsubst < k8s/deployment.yaml | kubectl apply -f -
                        envsubst < k8s/ingress.yaml | kubectl apply -f -
                    """
                }
            }
        }

        stage('Approval Gate') {
            steps {
                input message: "Verify Staging at http://rag-staging.verven.lab. Promote to Production?", ok: "Deploy!"
            }
        }

        stage('Deploy to Production') {
            steps {
                withKubeConfig([credentialsId: K8S_CREDS_ID]) {
                    sh "kubectl create namespace production --dry-run=client -o yaml | kubectl apply -f -"
                    sh """
                        export TAG=${TAG}
                        export GROQ_API_KEY=${GROQ_API_KEY}
                        export NAMESPACE=production
                        export DNS_NAME=rag-prod.verven.lab
                        envsubst < k8s/deployment.yaml | kubectl apply -f -
                        envsubst < k8s/ingress.yaml | kubectl apply -f -
                    """
                }
            }
        }
    }
}