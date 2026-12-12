output "url" {
  description = "Public URL of the API."
  value       = google_cloud_run_v2_service.api.uri
}

output "github_variables" {
  description = "Repository variables for the deploy job (Settings > Secrets and variables > Actions > Variables)."
  value = var.github_repository == "" ? null : {
    GCP_PROJECT_ID                 = var.project_id
    GCP_REGION                     = var.region
    GCP_WORKLOAD_IDENTITY_PROVIDER = google_iam_workload_identity_pool_provider.github[0].name
    GCP_DEPLOY_SERVICE_ACCOUNT     = google_service_account.deployer[0].email
  }
}
