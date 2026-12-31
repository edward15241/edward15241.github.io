/* 漸進增強：沒有 JavaScript 時頁面仍然完整可讀。 */

/* 深色 / 淺色切換，選擇記在瀏覽器裡 */
(function () {
  var KEY = 'theme';
  var root = document.documentElement;

  try {
    var saved = localStorage.getItem(KEY);
    if (saved === 'dark' || saved === 'light') { root.setAttribute('data-theme', saved); }
  } catch (e) { /* 無痕模式等情況，忽略 */ }

  document.addEventListener('click', function (e) {
    var btn = e.target.closest && e.target.closest('#themeToggle');
    if (!btn) { return; }
    var systemDark = window.matchMedia('(prefers-color-scheme: dark)').matches;
    var current = root.getAttribute('data-theme') || (systemDark ? 'dark' : 'light');
    var next = current === 'dark' ? 'light' : 'dark';
    root.setAttribute('data-theme', next);
    try { localStorage.setItem(KEY, next); } catch (e) { /* 忽略 */ }
  });
})();

/* 頁尾年份 */
(function () {
  var y = document.getElementById('year');
  if (y) { y.textContent = new Date().getFullYear(); }
})();

/* tag 篩選（論文心得列表）。選了哪個 tag 記在網址的 #tag=，可以分享，也能按上一頁。 */
(function () {
  var box = document.getElementById('tagFilter');
  if (!box) { return; }
  var SHORT = 12;               /* 收合時顯示幾個 */
  var each = Array.prototype.forEach;
  var buttons = box.querySelectorAll('[data-tag]');
  var entries = document.querySelectorAll('.entry[data-tags]');
  var status = document.getElementById('tagStatus');
  var clear = document.getElementById('tagClear');
  var more = document.getElementById('tagMore');
  var open = false;

  function current() {
    var m = /^#tag=([a-z0-9-]+)$/.exec(location.hash);
    return m ? m[1] : '';
  }

  function has(entry, tag) {
    return (' ' + entry.getAttribute('data-tags') + ' ').indexOf(' ' + tag + ' ') !== -1;
  }

  function update() {
    var tag = current();
    var shown = 0;
    var name = '';
    each.call(entries, function (e) {
      e.hidden = !!tag && !has(e, tag);
      if (!e.hidden) { shown += 1; }
    });
    if (tag && !shown) {        /* 網址裡的 tag 不存在，當作沒有篩選 */
      tag = '';
      each.call(entries, function (e) { e.hidden = false; });
    }
    each.call(buttons, function (b, i) {
      var on = b.getAttribute('data-tag') === tag;
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
      b.hidden = !open && !on && i >= SHORT;
    });
    if (tag) {
      name = document.querySelector('.tags a[href$="#tag=' + tag + '"]').textContent;
    }
    status.textContent = tag ? name + '：' + shown + ' 篇' : '';
    clear.hidden = !tag;
    more.hidden = buttons.length <= SHORT;
    more.textContent = open ? '收合' : '更多 tag';
    more.setAttribute('aria-expanded', open ? 'true' : 'false');
  }

  function go(tag) {
    history.pushState(null, '', tag ? '#tag=' + tag : location.pathname + location.search);
    update();
  }

  each.call(buttons, function (b) {
    b.addEventListener('click', function () {
      var tag = b.getAttribute('data-tag');
      go(tag === current() ? '' : tag);
    });
  });
  clear.addEventListener('click', function () { go(''); });
  more.addEventListener('click', function () { open = !open; update(); });
  window.addEventListener('hashchange', function () {
    update();
    if (current()) { box.scrollIntoView(); }    /* 從列表裡的 tag 點過來，回到最上面看結果 */
  });
  window.addEventListener('popstate', update);

  box.hidden = false;
  update();
})();
