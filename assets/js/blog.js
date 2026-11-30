const blogThemeButton = document.getElementById('darkModeToggle');

function applyBlogTheme(isDark) {
    document.body.classList.toggle('dark-mode', isDark);
    blogThemeButton.setAttribute('aria-pressed', String(isDark));
    blogThemeButton.textContent = isDark ? '☀️' : '🌙';
}

let savedBlogTheme;
try {
    savedBlogTheme = localStorage.getItem('theme');
} catch (error) {
    if (error.name !== 'SecurityError') throw error;
}
applyBlogTheme(savedBlogTheme === 'dark');
blogThemeButton.hidden = false;

blogThemeButton.addEventListener('click', () => {
    const isDark = !document.body.classList.contains('dark-mode');
    applyBlogTheme(isDark);
    try {
        localStorage.setItem('theme', isDark ? 'dark' : 'light');
    } catch (error) {
        if (error.name !== 'SecurityError' && error.name !== 'QuotaExceededError') throw error;
    }
});

const blogBackToTop = document.getElementById('backToTop');
if (blogBackToTop) {
    window.addEventListener('scroll', () => {
        blogBackToTop.classList.toggle('show', window.scrollY > 400);
    }, { passive: true });
    blogBackToTop.addEventListener('click', () => window.scrollTo({ top: 0 }));
}

const blogSearch = document.getElementById('blog-search');
if (blogSearch) {
    const catalog = blogSearch.closest('.blog-catalog');
    const query = document.getElementById('article-query');
    const clear = document.getElementById('article-search-clear');
    const count = document.getElementById('article-count');
    const noResults = document.getElementById('blog-no-results');
    const topics = document.querySelectorAll('.blog-topics a');

    function foldText(value) {
        return value.toLowerCase().normalize('NFD').replace(/\p{M}/gu, '');
    }

    const groups = Array.from(document.querySelectorAll('[data-blog-group]'), element => {
        const topic = element.querySelector('h2').textContent;
        return {
            element,
            posts: Array.from(element.querySelectorAll('[data-blog-post]'), post => ({
                element: post,
                text: foldText(`${topic} ${post.textContent}`),
            })),
        };
    });

    function updateTopicIndicator() {
        const activeHash = query.value.trim() ? '' : window.location.hash;
        for (const topic of topics) {
            if (topic.hash === activeHash) {
                topic.setAttribute('aria-current', 'location');
            } else {
                topic.removeAttribute('aria-current');
            }
        }
    }

    function filterPosts() {
        const words = foldText(query.value).trim().split(/\s+/).filter(Boolean);
        let matches = 0;
        for (const group of groups) {
            let visible = 0;
            for (const post of group.posts) {
                const match = words.every(word => post.text.includes(word));
                post.element.hidden = !match;
                visible += Number(match);
            }
            group.element.hidden = visible === 0;
            matches += visible;
        }
        count.textContent = `${matches} ${matches === 1 ? 'article' : 'articles'}`;
        clear.hidden = query.value === '';
        noResults.hidden = matches !== 0;
        catalog.toggleAttribute('data-searching', words.length > 0);
        updateTopicIndicator();
    }

    // Keep the query in the URL so Back, Reload, and shared links restore the results.
    function rememberQuery() {
        const url = new URL(window.location.href);
        const value = query.value.trim();
        if (value) {
            url.searchParams.set('q', value);
        } else {
            url.searchParams.delete('q');
        }
        if (url.href === window.location.href) return;
        try {
            window.history.replaceState(window.history.state, '', url);
        } catch (error) {
            if (error.name !== 'SecurityError') throw error;
        }
    }

    function resetSearch() {
        query.value = '';
        filterPosts();
        rememberQuery();
    }

    query.addEventListener('input', filterPosts);
    query.addEventListener('change', rememberQuery);
    query.addEventListener('keydown', event => {
        if (event.isComposing) return;
        if (event.key === 'Escape' && query.value) {
            event.preventDefault();
            resetSearch();
        } else if (event.key === 'Enter' && query.value.trim()) {
            const firstResult = document.querySelector('[data-blog-post]:not([hidden]) .blog-post-link');
            if (firstResult) {
                event.preventDefault();
                firstResult.focus();
            }
        }
    });
    clear.addEventListener('click', () => {
        resetSearch();
        query.focus();
    });
    window.addEventListener('hashchange', updateTopicIndicator);
    for (const topic of topics) {
        topic.addEventListener('click', resetSearch);
    }
    const savedQuery = new URLSearchParams(window.location.search).get('q');
    if (savedQuery && !query.value) query.value = savedQuery;
    filterPosts();
}

if (navigator.clipboard) {
    for (const button of document.querySelectorAll('.blog-copy')) {
        const code = button.closest('figure').querySelector('code');
        let resetLabel;
        button.hidden = false;
        button.addEventListener('click', async () => {
            try {
                await navigator.clipboard.writeText(code.textContent);
                button.textContent = 'Copied';
            } catch {
                button.textContent = 'Select code to copy';
            }
            clearTimeout(resetLabel);
            resetLabel = setTimeout(() => {
                button.textContent = 'Copy';
            }, 2000);
        });
    }
}
