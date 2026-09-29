{{- define "gliner-ner.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{- define "gliner-ner.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- $name := default .Chart.Name .Values.nameOverride }}
{{- if contains $name .Release.Name }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}
{{- end }}

{{- define "gliner-ner.chart" -}}
{{- printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
{{- end }}

{{- define "gliner-ner.labels" -}}
app.kubernetes.io/name: {{ include "gliner-ner.name" . }}
helm.sh/chart: {{ include "gliner-ner.chart" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{- define "gliner-ner.selectorLabels" -}}
app.kubernetes.io/name: {{ include "gliner-ner.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}

{{- define "gliner-ner.serviceAccountName" -}}
{{- if .Values.serviceAccount.create }}
{{- default (include "gliner-ner.fullname" .) .Values.serviceAccount.name }}
{{- else }}
{{- default "default" .Values.serviceAccount.name }}
{{- end }}
{{- end }}

{{/*
Adapter root handed to the container as GLINER_MULTI_LORA_ADAPTER_DIR.
The code derives every per-site path (LoRA weights, product_type lookup) from
this one directory, so the on-disk layout is decided here and nowhere else.
  persistence off : adapter.directory (baked-in synthetic adapters)
  persistence on  : <mountPath>/gliner              (per-cluster PV, legacy layout)
                    <mountPath>/gliner/<region>     (shared Filestore, adapter.region set)
*/}}
{{- define "gliner-ner.adapterDir" -}}
{{- if .Values.adapter.persistence.enabled -}}
{{- $root := printf "%s/gliner" .Values.adapter.persistence.mountPath -}}
{{- with .Values.adapter.region -}}{{- $root = printf "%s/%s" $root . -}}{{- end -}}
{{- $root -}}
{{- else -}}
{{- .Values.adapter.directory -}}
{{- end -}}
{{- end }}
