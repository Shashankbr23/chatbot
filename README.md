# SOVRA — Precision AI Shopping Intelligence

> **Discover with precision. Shop with clarity.**

**SOVRA** is a full-stack, AI-powered smart shopping platform that unites **Conversational Product Discovery** and **CNN-Based Computer Vision Product Classification** inside a bespoke Obsidian/Alabaster dual-theme interface.

---

## Core Applications

### 1. AI Product Query Assistant (`/api/chat/query`)
A multi-stage NLU, semantic synonym expansion, constraint filtering, and spec-comparison engine capable of answering complex natural-language shopping queries:
- **Use-Case Recommendations**: *"What are the best laptops for engineering students?"*, *"Suggest shoes for everyday use."*
- **Precision Budget Filtering**: *"Show me smartphones under ₹30,000."*, *"Which products are available under ₹5,000?"*
- **Deep Feature Lookup**: *"What are the features of Samsung Galaxy S25?"*
- **Side-by-Side Comparison Matrix**: *"Compare HP and Lenovo laptops."*
- **Attribute Ranking**: *"Which headphones have better battery life?"*
- **Context-Aware Follow-Ups**: *"Explain the specifications of this laptop."* (tracks active product context)
- **Value-Index Analysis**: *"Which product provides better value for money?"*

### 2. Image-Based Product Classification (`/api/vision/classify`)
A TensorFlow.js computer vision pipeline supporting PNG, JPEG, and WebP product photos:
1. Magic-byte signature & resolution validation
2. RGB tensor normalization & bilinear resize (`112×112`)
3. Multi-scale `Conv2D` edge/spatial feature extraction (`SovraConvNet`) + optional `MobileNetV2` ImageNet semantic fusion
4. Softmax category prediction across 5 core categories (**Electronics**, **Clothing**, **Footwear**, **Accessories**, **Home Appliances**) with 7×7 spatial activation heatmap
5. Database matching, complementary product recommendations, and future-ready individual SKU prototype recognition

---

## Quick Start

```bash
npm install
npm run dev
```

- **Frontend (Vite + React + TypeScript)**: `http://localhost:5173`
- **Backend API (Express + TensorFlow.js)**: `http://localhost:4000`

### Production Build & Verification
```bash
npm run typecheck
npm test
npm run build
```
