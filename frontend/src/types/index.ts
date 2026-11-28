export interface Checkpoint {
  config: 'no_port' | 'with_port';
  seed: number;
  model_name: string;
  model_key: 'model_a' | 'model_b';
  filename: string;
  rel_path: string;
  byte_size: number;
  sha256: string;
  task_id: number;
  strategy: 'naive' | 'ewc';
  lambda_reg: number;
  input_dim: number;
  hidden_dim: number;
  output_dim: number;
  num_parameters: number;
  checkpoint_id?: string;
}

export interface HealthStatus {
  status: string;
  ready: boolean;
  torch_version: string;
  device: string;
  active_checkpoint_id: string;
  feature_configuration: string;
  input_dimension: number;
}

export interface ModelInfo {
  checkpoint_id: string;
  model_strategy: string;
  seed: number;
  feature_configuration: string;
  input_dimension: number;
  model_architecture: string;
  parameter_count: number;
  ewc_lambda?: number | null;
  checkpoint_sha256: string;
  preprocessor_filename: string;
  preprocessor_sha256: string;
  inference_device: string;
  supported_classes: string[];
}

export interface SinglePredictResult {
  checkpoint_id: string;
  predicted_class: string;
  predicted_class_index: number;
  class_probabilities: Record<string, number>;
  latency_ms: number;
  device: string;
}

export interface BatchPredictionRow {
  row_index: number;
  predicted_class: string;
  predicted_class_index: number;
  class_probabilities: Record<string, number>;
  ground_truth_label?: string | null;
}

export interface BatchPredictResult {
  checkpoint_id: string;
  total_flows: number;
  predicted_class_distribution: Record<string, number>;
  predictions: BatchPredictionRow[];
  total_latency_ms: number;
  average_latency_per_flow_ms: number;
  throughput_flows_per_sec: number;
  device: string;
}

export interface OperationalMetrics {
  total_prediction_requests: number;
  successful_requests: number;
  failed_requests: number;
  total_flows_processed: number;
  batch_requests_count: number;
  latency: {
    mean_ms: number;
    p50_ms: number;
    p95_ms: number;
    max_ms: number;
  };
  predictions_by_class: Record<string, number>;
  uptime_seconds: number;
  note: string;
}

export interface ModelComparisonRow {
  Setting: string;
  Model: string;
  'Average Task Accuracy (%)': string;
  'Catastrophic Forgetting (%)': string;
  'Backward Transfer (BWT %)': string;
  'Global Accuracy (%)': string;
  'Global Macro F1': string;
  'P-value vs Naive (Macro F1)': string;
}

export interface ClassDistributionRow {
  Setting: string;
  Class: string;
  Class_ID: string;
  Total_Pool: string;
  Global_Train: string;
  Global_Val: string;
  Global_Test: string;
  Task_1_Train: string;
  Task_2_Train: string;
  Task_3_Train: string;
}
