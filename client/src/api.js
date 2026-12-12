const API_BASE = import.meta.env.VITE_API_URL || 'http://localhost:5000/api';

export async function getLatestAgriVisionData() {
  const [sensor, prediction] = await Promise.all([
    fetch(`${API_BASE}/sensor/latest`).then((response) => response.json()),
    fetch(`${API_BASE}/prediction/latest`).then((response) => response.json()),
  ]);
  return { sensor, prediction };
}

export async function submitCropImage(file, fields = {}) {
  const body = new FormData();
  body.append('image', file);
  Object.entries(fields).forEach(([key, value]) => body.append(key, value));
  const response = await fetch(`${API_BASE}/prediction`, { method: 'POST', body });
  if (!response.ok) throw new Error('Crop analysis failed');
  return response.json();
}
