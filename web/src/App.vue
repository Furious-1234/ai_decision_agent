<template>
  <div class="app-shell">
    <aside class="app-nav">
      <div class="brand-mark">AI</div>
      <div class="brand-title">产品助手</div>
      <nav class="nav-links">
        <RouterLink to="/chat" class="nav-link"><span>✦</span> 产品问答</RouterLink>
        <RouterLink to="/import" class="nav-link"><span>▤</span> 知识导入</RouterLink>
      </nav>
      <div class="nav-footer">企业知识库</div>
    </aside>
    <main class="app-main"><RouterView /></main>
  </div>
</template>
