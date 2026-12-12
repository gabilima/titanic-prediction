variable "project_id" {
  description = "Google Cloud project that hosts the API."
  type        = string
}

variable "region" {
  description = "Cloud Run region. Free-tier usage is priced on the us-central1 rates."
  type        = string
  default     = "us-central1"
}

variable "image" {
  description = "Container image to run. CI publishes it to GitHub Container Registry."
  type        = string
  default     = "ghcr.io/gabilima/titanic-prediction:latest"
}

variable "api_keys" {
  description = "Comma-separated API keys. Stored in Secret Manager, and also in the Terraform state."
  type        = string
  sensitive   = true
}

variable "max_instances" {
  description = "Upper bound on instances, which also caps the bill."
  type        = number
  default     = 2
}

variable "github_repository" {
  description = "owner/name of the repository whose main branch may deploy (empty: no CI deploys)."
  type        = string
  default     = "gabilima/titanic-prediction"
}
