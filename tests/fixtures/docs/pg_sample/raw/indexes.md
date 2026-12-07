---
title: Index Types in PostgreSQL
author: PostgreSQL Docs Team
published_at: 2026-01-15
language: en
---

# Chapter 11. Indexes

PostgreSQL provides several index types including B-tree, Hash, GiST, SP-GiST, GIN, and BRIN.
Each index type uses a different algorithm best suited to different query predicates.

## 11.2 Index Types

B-tree indexes handle equality and range queries on sortable data types.
When a table column has high cardinality, a B-tree index scan is typically chosen by the planner.

## 11.5 Combining Multiple Indexes

A bitmap index scan collects TIDs from one or more indexes into an in-memory bitmap before fetching heap pages in physical order.
