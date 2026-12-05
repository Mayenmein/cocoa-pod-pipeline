# Problem Statement: Automated Cocoa Pod Disease & Pest Detection

## Context & Background
Cocoa is one of Cameroon's primary cash crops and serves as the main source of livelihood for hundreds of thousands of smallholder farmers and rural households, while contributing significantly to national agricultural export revenue. However, cocoa production is frequently threatened by pod-damaging diseases and pests—most notably **black pod rot** (*Phytophthora* spp.) and **cocoa pod borer** infestations. When left undetected or misdiagnosed in the field, these conditions spread rapidly across farms, destroying harvests, reducing bean quality, and causing severe financial losses for individual farmers as well as broader economic damage to the agricultural sector.

## The Core Challenge
Early intervention is critical to containing pod diseases and pests, yet smallholder farmers often lack timely access to agricultural extension officers or plant pathology experts. Manual visual inspection across large farms is slow, inconsistent, and prone to late diagnosis—by the time symptoms are recognized, substantial yield loss has already occurred. Meanwhile, existing automated deep learning models are often too heavy to run efficiently on low-cost smartphones or resource-constrained field devices used by farmers and extension workers.

## Project Objective
This project aims to build a lightweight, accurate, and deployable computer vision pipeline capable of classifying cocoa pod images into three actionable states:
* **Healthy**
* **Cocoa Pod Borer**
* **Black Pod Rot**

## Technical & Operational Constraints
* **Edge & Resource Efficiency:** The model must maintain a small memory footprint and low inference latency so it can run reliably on consumer hardware, mobile devices, or lightweight web dashboards without requiring high-end GPUs.
* **Balanced Multi-Class Performance:** Because missing a disease or pest outbreak carries high economic cost, performance is evaluated using **Macro F1-score** to ensure strong, balanced detection across all three classes rather than favoring only the majority class.
* **Leak-Free Generalization:** Models must generalize reliably to unseen pod images captured under varied lighting and field conditions without relying on validation-set overfitting.

## Expected Impact
By providing fast, accessible visual screening of cocoa pods, this solution empowers farmers and agricultural extension workers to identify pod borer and black pod rot early, apply targeted treatments promptly, minimize crop loss, and protect both household incomes and Cameroon's cocoa economy.