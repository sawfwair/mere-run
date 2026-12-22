<script setup lang="ts">
import { withBase } from 'vitepress'
import { useMereDocsThemeConfig } from '../config'

const themeConfig = useMereDocsThemeConfig()
</script>

<template>
  <nav class="mere-docs-network" :aria-label="themeConfig.docsNetworkLabel">
    <span class="mere-docs-network-kicker">{{ themeConfig.docsNetworkLabel }}</span>
    <a v-for="link in themeConfig.docsNetworkLinks" :key="`${link.text}:${link.href}`" :href="withBase(link.href)">
      {{ link.text }}
    </a>
  </nav>
</template>
