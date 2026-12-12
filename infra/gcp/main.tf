locals {
  service_name = "titanic-api"
}

resource "google_project_service" "apis" {
  for_each = toset([
    "run.googleapis.com",
    "secretmanager.googleapis.com",
    "iam.googleapis.com",
    "iamcredentials.googleapis.com",
    "sts.googleapis.com",
  ])
  service            = each.value
  disable_on_destroy = false
}

# Identity the API runs as: it can read the API keys and nothing else.
resource "google_service_account" "api" {
  account_id   = "titanic-api"
  display_name = "Titanic prediction API (Cloud Run)"
}

resource "google_secret_manager_secret" "api_keys" {
  secret_id = "titanic-api-keys"
  replication {
    auto {}
  }
  depends_on = [google_project_service.apis]
}

resource "google_secret_manager_secret_version" "api_keys" {
  secret      = google_secret_manager_secret.api_keys.id
  secret_data = var.api_keys
}

resource "google_secret_manager_secret_iam_member" "api_reads_keys" {
  secret_id = google_secret_manager_secret.api_keys.id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.api.email}"
}

resource "google_cloud_run_v2_service" "api" {
  name                = local.service_name
  location            = var.region
  ingress             = "INGRESS_TRAFFIC_ALL"
  deletion_protection = false

  template {
    service_account = google_service_account.api.email
    # The API runs inference one request at a time per process (see "Load test" in
    # the README), so a few concurrent requests per instance is enough.
    max_instance_request_concurrency = 20

    scaling {
      min_instance_count = 0 # scale to zero: no traffic, no compute bill
      max_instance_count = var.max_instances
    }

    containers {
      image = var.image

      ports {
        container_port = 8000
      }

      resources {
        limits = {
          cpu    = "1"
          memory = "512Mi"
        }
        cpu_idle          = true # CPU only while handling requests (request-based billing)
        startup_cpu_boost = true
      }

      env {
        name  = "RATE_LIMIT_PER_SECOND"
        value = "20"
      }
      env {
        name  = "RATE_LIMIT_BURST"
        value = "40"
      }
      env {
        name = "API_KEYS"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.api_keys.secret_id
            version = "latest"
          }
        }
      }

      startup_probe {
        http_get {
          path = "/ready"
        }
        period_seconds    = 2
        failure_threshold = 15
      }
      liveness_probe {
        http_get {
          path = "/health"
        }
      }
    }
  }

  depends_on = [
    google_project_service.apis,
    google_secret_manager_secret_version.api_keys,
    google_secret_manager_secret_iam_member.api_reads_keys,
  ]

  lifecycle {
    # CI deploys new images (see github.tf); Terraform should not roll them back.
    ignore_changes = [template[0].containers[0].image, client, client_version]
  }
}

# Anyone can reach the service; the API key protects /api/v1.
resource "google_cloud_run_v2_service_iam_member" "public" {
  name     = google_cloud_run_v2_service.api.name
  location = google_cloud_run_v2_service.api.location
  role     = "roles/run.invoker"
  member   = "allUsers"
}
