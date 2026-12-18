use leptos::prelude::*;

use crate::i18n::Msg;
use crate::state::{Tab, use_studio};

#[component]
pub fn FaqPanel() -> AnyView {
    let st = use_studio();
    view! {
        <section class="panel" hidden=move || st.active_tab.get() != Tab::Faq>
            <header class="page-head">
                <h1>{move || st.t(Msg::FaqTitle)}</h1>
            </header>
            <article class="prose desk-section">
                <h2>{move || st.t(Msg::FaqModelsTitle)}</h2>
                <p>{move || st.t(Msg::FaqModelsBody)}</p>

                <h2>{move || st.t(Msg::FaqControlsTitle)}</h2>
                <p>{move || st.t(Msg::FaqControlsBody)}</p>

                <h2>{move || st.t(Msg::FaqCoverTitle)}</h2>
                <p>{move || st.t(Msg::FaqCoverBody)}</p>

                <h2>{move || st.t(Msg::FaqTrainTitle)}</h2>
                <p>{move || st.t(Msg::FaqTrainBody)}</p>

                <h2>{move || st.t(Msg::FaqPathsTitle)}</h2>
                <p>{move || st.t(Msg::FaqPathsBody)}</p>

                <h2>{move || st.t(Msg::FaqShortcutsTitle)}</h2>
                <p>{move || st.t(Msg::FaqShortcutsBody)}</p>
            </article>
        </section>
    }
    .into_any()
}
