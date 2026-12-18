(() => {
  const header = document.querySelector('.landing-header, .sidebar');
  const brand = header?.querySelector('.brand');
  if (!brand) return;

  const toggle = document.createElement('button');
  toggle.type = 'button';
  toggle.className = 'mobile-menu';
  const setOpen = open => {
    toggle.setAttribute('aria-expanded', String(open));
    toggle.textContent = open ? 'Закрыть' : 'Меню';
  };
  setOpen(false);
  brand.after(toggle);
  toggle.addEventListener('click', () => setOpen(toggle.ariaExpanded !== 'true'));
  header.addEventListener('click', event => {
    if (event.target.closest('a, .run-link')) setOpen(false);
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && toggle.ariaExpanded === 'true') {
      setOpen(false);
      toggle.focus();
    }
  });
  matchMedia('(max-width: 760px)').addEventListener('change', () => setOpen(false));
})();
