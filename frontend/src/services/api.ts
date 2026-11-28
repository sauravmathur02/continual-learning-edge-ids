import axios from 'axios';
import type {
  HealthStatus,
  ModelInfo,
  SinglePredictResult,
  BatchPredictResult,
  OperationalMetrics,
  Checkpoint,
} from '../types';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000';

const client = axios.create({
  baseURL: API_BASE_URL,
  timeout: 45000,
});

export const api = {
  async getHealth(): Promise<HealthStatus> {
    const res = await client.get<HealthStatus>('/health');
    return res.data;
  },

  async getModelInfo(checkpointId?: string): Promise<ModelInfo> {
    const params = checkpointId ? { checkpoint_id: checkpointId } : {};
    const res = await client.get<ModelInfo>('/model/info', { params });
    return res.data;
  },

  async listCheckpoints(): Promise<{ total: number; default_checkpoint_id: string; checkpoints: Checkpoint[] }> {
    const res = await client.get('/checkpoints');
    return res.data;
  },

  async predictSingle(features: Record<string, number>, checkpointId?: string): Promise<SinglePredictResult> {
    const res = await client.post<SinglePredictResult>('/predict', {
      features,
      checkpoint_id: checkpointId || undefined,
    });
    return res.data;
  },

  async predictBatch(file: File, checkpointId?: string): Promise<BatchPredictResult> {
    const formData = new FormData();
    formData.append('file', file);
    if (checkpointId) {
      formData.append('checkpoint_id', checkpointId);
    }
    const res = await client.post<BatchPredictResult>('/predict/batch', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    });
    return res.data;
  },

  async getMetrics(): Promise<OperationalMetrics> {
    const res = await client.get<OperationalMetrics>('/metrics');
    return res.data;
  },
};

